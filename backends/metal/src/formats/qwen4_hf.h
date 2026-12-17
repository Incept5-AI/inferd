// Qwen4-35B-A3B straight from Qwen's Hugging Face releases (qwen4-hf lane, 4 Dec 2026): Qwen/Qwen4-35B-A3B (bf16) and
// Qwen/Qwen4-35B-A3B-FP8 (routed experts e4m3 with fp32 128 x 128 block scales, the n-gram table e4m3 with one bf16
// scale, everything else bf16). Qwen4HfSource presents the bf16 tensors an mlx-lm (PR 2141, models/qwen4_exp
// checkpoint.py `sanitize`) load of the same files holds, under the canonical MLX names the Qwen4 loaders read; a
// ConvertedSource on top (Sanitize::hf_qwen4: the 1 + w norm folds, conv1d shape, affine quantisation at load, router
// kept bf16) then gives the bytes `mlx_lm.convert(q_bits, q_group_size=64)` of the same checkpoint writes.
// What sanitize does, and where it is done here:
//   - prefixes model.language_model. -> model.; lm_head. kept; model.visual.* not served (dropped); mtp.* (the MTP head:
//     fc_embedding / fc_hidden, pre_fc norms, one MoE + QSA attention layer, its own mixer) kept under mtp.*, through
//     the same expert / inject / norm handling as the trunk (pre_fc_norm_* are not in the fold list: stored w, as the
//     MTP drafter reads them). A start without MTP never reads them (the conversion cache lists them unwritten: weights.h)
//   - n-gram constants: layer_multipliers kept (the engine reads it); ngram_heads_offsets / vocab_sizes read to split
//     the table, then dropped (the engine rebuilds them from the config)
//   - FP8 experts: from_fp8 (e4m3fn) -> bf16, x weight_scale_inv per 128 x 128 block in fp32, -> bf16 (RNE)
//   - FP8 n-gram table: from_fp8 -> bf16, x the bf16 weight_scale, -> bf16 (RNE)
//   - experts: bf16 fused gate_up_proj [E, 2I, H] -> switch_mlp.gate_proj (rows [0, I)) / up_proj (rows [I, 2I));
//     down_proj [E, H, I] -> switch_mlp.down_proj; per-expert experts.e.*_proj stacked as [E, N, K]
//   - block_inject_weight rows appended to input_mix_weight_down (the hyper-connection down projection)
//   - n-gram shard_i (equal row shards) re-split into one table per head (ngram_embedding.h) by the head sizes
// NVIDIA ModelOpt NVFP4 checkpoints (nvidia/Qwen4-35B-A3B-NVFP4, RadixArk's; nvfp4-mac lane, 16 Dec 2026): routed
// experts NVFP4 (formats/nvfp4.h), the n-gram table FP8 E4M3 with one F32 scale, the rest bf16. Such a checkpoint is
// served natively (`native`): the expert stacks and the FP8 table leave this source's tensor set (never decoded, never
// re-quantised, never written to the conversion cache). The loaders read the experts through native_stack /
// native_read (rows repacked, no value changed; kernels/moe/gguf_dec.h type 100) and the table through ngram_fp8
// (rows read from the file per step: PleTable). Only the routed experts may be NVFP4.
// Every value transform is exact relative to mlx-lm's (same fp32 arithmetic and rounding); quantisation happens in the
// ConvertedSource. Host-only: plain C++.
#pragma once
#include <dispatch/dispatch.h>
#include <array>
#include <cmath>
#include <regex>
#include "source.h"
#include "affine.h"
#include "nvfp4.h"

namespace formats {

// e4m3fn (no infinities; 0x7f / 0xff NaN) -> float, as mx.from_fp8.
inline float e4m3_decode(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v;
  if (e == 15 && m == 7) v = NAN;
  else if (e == 0) v = std::ldexp((float)m, -9);
  else v = std::ldexp(1.0f + m / 8.0f, e - 7);
  return s ? -v : v;
}
inline float e4m3_f(uint8_t b) {  // the same values from a table (~30 G decodes per FP8 load)
  static const auto lut = [] { std::array<float, 256> t{}; for (int i = 0; i < 256; i++) t[i] = e4m3_decode((uint8_t)i); return t; }();
  return lut[b];
}

struct Qwen4HfSource : TensorSource {
  std::unique_ptr<SafetensorsSource> inner;
  bool fp8 = false;
  struct Part { TensorInfo ti; int64_t row0 = 0, rows = 0; TensorInfo scale; bool has_scale = false; };
  struct Recipe {
    enum Kind { Concat, Experts } kind;
    std::vector<Part> parts;  // Concat: row ranges appended in order; Experts: one per expert (whole tensors)
    int64_t E = 0, N = 0, K = 0;
    uint16_t tscale = 0;  // n-gram FP8: the bf16 table scale (0: none)
  };
  std::vector<Recipe> rec;  // synthesised tensor i has fd = -(i + 1)
  size_t n_fp8 = 0;

  // ---- NVFP4 (native): see the header comment
  bool native = false;
  struct NvPart { TensorInfo w, sc, s2; };
  struct NvStack { int64_t E = 0, N = 0, K = 0; std::vector<NvPart> parts; };  // one part per expert
  std::map<std::string, NvStack> nv_src;  // canonical switch_mlp weight name -> the per-expert source tensors
  struct NgramFp8 {  // the FP8 n-gram table as the checkpoint stores it: equal row shards [R, W], one scale
    std::vector<TensorInfo> shards;
    int64_t R = 0, W = 0;
    float scale = 0;
    std::vector<int64_t> sizes, offs;  // the checkpoint's head sizes and offsets (the engine checks its own against them)
  };
  std::map<std::string, NgramFp8> ng_fp8;  // canonical table prefix (...ngram_embedding) -> table
  struct NativeStack { uint32_t type = 0; int E = 0, N = 0, K = 0; size_t rb = 0; std::vector<std::string> srcs; std::vector<int> ns; };
  // An NVFP4 weight: U8 codes with an F8_E4M3 weight_scale and an F32 weight_scale_2 beside it.
  bool nv_weight(const std::string& k) const {
    const auto& T = inner->t;
    auto it = T.find(k);
    return it != T.end() && it->second.dtype == "U8" && T.count(k + "_scale") && T.count(k + "_scale_2");
  }
  NvPart nv_part(const std::string& k) const {
    const auto& T = inner->t;
    const TensorInfo &w = T.at(k), &sc = T.at(k + "_scale"), &s2 = T.at(k + "_scale_2");
    if (w.shape.size() != 2 || w.shape[0] < 1 || w.shape[1] < 1) bad(k, "NVFP4: expected a 2-D U8 weight");
    const int64_t N = w.shape[0], K = w.shape[1] * 2;
    if (K % nvfp4::kBlock) bad(k, "NVFP4: K " + std::to_string(K) + " is not a multiple of 256");
    if (sc.dtype != "F8_E4M3" || sc.shape != std::vector<int64_t>{N, K / 16}) bad(k + "_scale", "NVFP4: expected F8_E4M3 [N, K / 16]");
    if (s2.dtype != "F32" || s2.nbytes != 4) bad(k + "_scale_2", "NVFP4: expected an F32 scalar");
    return {w, sc, s2};
  }
  bool native_has(const std::string& c) const { return nv_src.count(c) > 0; }
  // nv_hdr false (NVFP4_ROWHDR=0): type-101 rows (no header) and a side table of weight_scale_2 (nvfp4.h)
  NativeStack native_stack(const std::vector<std::string>& canon, bool nv_hdr = true) const {
    NativeStack st;
    for (auto& c : canon) {
      auto it = nv_src.find(c);
      if (it == nv_src.end()) bad(c, "not a native NVFP4 stack");
      const NvStack& s = it->second;
      if (st.srcs.empty()) {
        st.type = nv_hdr ? nvfp4::kType : nvfp4::kTypeSide;
        st.E = (int)s.E; st.K = (int)s.K; st.rb = nvfp4::row_bytes(s.K, nv_hdr);
      }
      else if (s.E != st.E || s.K != st.K) bad(c, "parts of one native stack differ in shape");
      st.srcs.push_back(c);
      st.ns.push_back((int)s.N);
      st.N += (int)s.N;
    }
    if (st.srcs.empty()) bad(dir, "empty native stack");
    return st;
  }
  size_t native_bytes(const NativeStack& st) const { return (size_t)st.E * st.N * st.rb; }
  // dst[e][n] = row n (parts stacked along N) of expert e, repacked (nvfp4::pack_row); in parallel over experts. A NaN
  // block scale or a non-finite / zero weight_scale_2 stops the load. Type 101: rows without the header, and
  // s2tab[e * parts + i] = part i's weight_scale_2 of expert e (the caller writes the table header).
  void native_read(const NativeStack& st, uint8_t* dst, size_t cap, float* s2tab = nullptr) const {
    if (cap < native_bytes(st)) bad(dir, "native stack: destination too small");
    const bool hdr = st.type == nvfp4::kType;
    if (!hdr && !s2tab) bad(dir, "native stack: type 101 needs a scale table");
    const Qwen4HfSource* self = this;
    const NativeStack* sp = &st;
    dispatch_apply((size_t)st.E, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t e) {
      int n0 = 0;
      for (size_t i = 0; i < sp->srcs.size(); i++) {
        const NvPart& p = self->nv_src.at(sp->srcs[i]).parts[e];
        const int64_t N = sp->ns[i], K = sp->K;
        std::vector<uint8_t> q((size_t)(N * K / 2)), sc((size_t)(N * K / 16));
        float s2 = 0;
        if (p.w.nbytes != q.size() || p.sc.nbytes != sc.size()) self->bad(sp->srcs[i], "NVFP4 expert " + std::to_string(e) + ": sizes");
        self->read_range(p.w, 0, q.size(), q.data());
        self->read_range(p.sc, 0, sc.size(), sc.data());
        self->read_range(p.s2, 0, 4, &s2);
        if (!std::isfinite(s2) || s2 == 0) self->bad(sp->srcs[i], "NVFP4 expert " + std::to_string(e) + ": weight_scale_2 is not finite and nonzero");
        for (uint8_t b : sc)
          if (nvfp4::e4m3_nan(b)) self->bad(sp->srcs[i], "NVFP4 expert " + std::to_string(e) + ": a NaN block scale");
        for (int64_t n = 0; n < N; n++)
          nvfp4::pack_row(q.data() + n * (K / 2), sc.data() + n * (K / 16), s2, K, dst + ((size_t)e * sp->N + n0 + n) * sp->rb, hdr);
        if (!hdr) s2tab[e * sp->srcs.size() + i] = s2;
        n0 += (int)N;
      }
    });
  }
  const NgramFp8* ngram_fp8(const std::string& canon_prefix) const {
    auto it = ng_fp8.find(canon_prefix);
    return it == ng_fp8.end() ? nullptr : &it->second;
  }
  // A ModelOpt NVFP4 checkpoint: any routed-expert weight in NVFP4 (the index alone, no tensor read).
  static bool nvfp4_dir(const SafetensorsSource& s) {
    static const std::regex xp(R"(.*\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)\.weight)");
    for (auto& [k, ti] : s.t)
      if (ti.dtype == "U8" && s.t.count(k + "_scale_2") && std::regex_match(k, xp)) return true;
    return false;
  }

  static bool ends(const std::string& s, const std::string& x) {
    return s.size() >= x.size() && s.compare(s.size() - x.size(), x.size(), x) == 0;
  }
  void read_range(const TensorInfo& ti, size_t off, size_t n, void* dst) const {
    if (inner->nocache) SafetensorsSource::read_direct(ti.fd, (char*)dst, n, ti.off + off);
    else if (!SafetensorsSource::pread_all(ti.fd, dst, n, ti.off + off)) { perror("pread (checkpoint truncated or unreadable?)"); exit(1); }
  }
  std::vector<int64_t> read_i64(const TensorInfo& ti) const {
    std::vector<int64_t> v(ti.nbytes / 8);
    inner->read(ti, v.data());
    return v;
  }
  [[noreturn]] void bad(const std::string& k, const std::string& what) const {
    fprintf(stderr, "invalid Qwen4 checkpoint %s: %s: %s\n", dir.c_str(), k.c_str(), what.c_str());
    exit(1);
  }
  TensorInfo synth(Recipe r, std::vector<int64_t> shape) {
    rec.push_back(std::move(r));
    size_t n = 2;
    for (auto d : shape) n *= (size_t)d;
    return TensorInfo{-(int)rec.size(), "BF16", shape, 0, n};
  }

  explicit Qwen4HfSource(const std::string& d) : inner(std::make_unique<SafetensorsSource>(d)) {
    dir = inner->dir;
    nocache = inner->nocache;
    cfg = inner->cfg;
    const auto& T = inner->t;
    native = nvfp4_dir(*inner);
    auto canon = [](const std::string& k) {
      return k.rfind("model.language_model.", 0) == 0 ? "model." + k.substr(21) : k;
    };
    static const std::regex xpert(R"((.*\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight)");
    static const std::regex shard(R"((.*\.ngram_embedding)\.shard_(\d+)\.weight)");
    std::map<std::pair<std::string, std::string>, std::map<int, std::string>> experts;  // (base, proj) -> e -> source key
    std::map<std::string, std::map<int, std::string>> shards;                            // table prefix -> i -> key
    std::map<std::string, std::pair<std::string, std::string>> inject;                   // down canonical -> (down key, inject key)
    for (auto& [k, ti] : T) {
      if (k.rfind("model.visual.", 0) == 0) continue;
      if (ends(k, ".weight_scale_inv") || ends(k, "ngram_embedding.weight_scale")) continue;  // read with their weights
      if (native && ends(k, ".weight_scale") && nv_weight(k.substr(0, k.size() - 6))) continue;  // NVFP4: with the weight
      if (native && ends(k, ".weight_scale_2") && nv_weight(k.substr(0, k.size() - 8))) continue;
      if (native && ends(k, ".input_scale") && nv_weight(k.substr(0, k.size() - 11) + "weight")) continue;  // W4A16: unused
      if (ends(k, "ple_embedding.ngram_heads_offsets") || ends(k, "ple_embedding.ngram_heads_vocab_sizes")) continue;
      std::smatch m;
      if (std::regex_match(k, m, xpert)) { experts[{m[1].str(), m[3].str()}][std::stoi(m[2].str())] = k; continue; }
      if (std::regex_match(k, m, shard)) { shards[m[1].str()][std::stoi(m[2].str())] = k; continue; }
      if (ends(k, "block_inject_weight.weight")) {
        const std::string p = k.substr(0, k.size() - std::string("block_inject_weight.weight").size());
        inject[canon(p) + "input_mix_weight_down.weight"].second = k;
        continue;
      }
      if (ends(k, "input_mix_weight_down.weight") && T.count(k.substr(0, k.size() - 28) + "block_inject_weight.weight")) {
        inject[canon(k)].first = k;
        continue;
      }
      const std::string c = canon(k);
      if (native && nv_weight(k)) bad(k, "NVFP4 outside the routed experts is not supported");
      if (ends(k, "mlp.experts.gate_up_proj")) {  // fused bf16 [E, 2I, H]: gate rows [0, I), up rows [I, 2I)
        if (ti.dtype != "BF16" || ti.shape.size() != 3 || ti.shape[1] % 2) bad(k, "expected BF16 [E, 2I, H]");
        const int64_t E = ti.shape[0], I = ti.shape[1] / 2, H = ti.shape[2];
        const std::string base = c.substr(0, c.size() - std::string("experts.gate_up_proj").size());
        for (int half = 0; half < 2; half++) {
          Recipe r{Recipe::Concat, {}, E, I, H};
          for (int64_t e = 0; e < E; e++) r.parts.push_back({ti, e * 2 * I + half * I, I});
          t[base + (half ? "switch_mlp.up_proj.weight" : "switch_mlp.gate_proj.weight")] = synth(std::move(r), {E, I, H});
        }
        continue;
      }
      if (ends(k, "mlp.experts.down_proj")) {  // fused bf16 [E, H, I]: the same bytes
        if (ti.dtype != "BF16" || ti.shape.size() != 3) bad(k, "expected BF16 [E, H, I]");
        t[c.substr(0, c.size() - std::string("experts.down_proj").size()) + "switch_mlp.down_proj.weight"] = ti;
        continue;
      }
      t[c] = ti;
    }
    // per-expert tensors (FP8 release): stacked [E, N, K], FP8 decoded with its block scales
    for (auto& [bp, es] : experts) {
      const auto& [base, proj] = bp;
      const int64_t E = (int64_t)es.size();
      if (!es.count(0) || !es.count((int)E - 1)) bad(base, "experts not numbered 0..E-1");
      const TensorInfo& t0 = T.at(es.at(0));
      if (t0.shape.size() != 2) bad(es.at(0), "expected a 2-D expert weight");
      if (native && nv_weight(es.at(0))) {  // NVFP4: the native stack (no synthesised tensor)
        NvStack ns;
        for (int64_t e = 0; e < E; e++) {
          const std::string& k = es.at((int)e);
          if (!nv_weight(k)) bad(k, "an expert of an NVFP4 stack is not NVFP4");
          ns.parts.push_back(nv_part(k));
          const auto& w = ns.parts.back().w;
          if (e == 0) ns.N = w.shape[0], ns.K = w.shape[1] * 2;
          else if (w.shape[0] != ns.N || w.shape[1] * 2 != ns.K) bad(k, "experts differ in shape");
        }
        ns.E = E;
        nv_src[canon(base) + ".switch_mlp." + proj + ".weight"] = std::move(ns);
        continue;
      }
      Recipe r{Recipe::Experts, {}, E, t0.shape[0], t0.shape[1]};
      for (int64_t e = 0; e < E; e++) {
        const std::string& k = es.at((int)e);
        const TensorInfo& ti = T.at(k);
        if (ti.shape != t0.shape || ti.dtype != t0.dtype) bad(k, "experts differ in shape or dtype");
        Part p{ti, 0, ti.shape[0], {}, false};
        if (ti.dtype == "F8_E4M3") {
          const std::string sk = k + "_scale_inv";
          if (!T.count(sk)) bad(k, "FP8 weight without weight_scale_inv");
          p.scale = T.at(sk);
          p.has_scale = true;
          const int64_t br = (r.N + 127) / 128, bc = (r.K + 127) / 128;
          if (p.scale.dtype != "F32" || p.scale.shape != std::vector<int64_t>{br, bc}) bad(sk, "expected F32 [ceil(N/128), ceil(K/128)]");
          n_fp8++;
        } else if (ti.dtype != "BF16") bad(k, "expert weight is " + ti.dtype + ", not BF16 or F8_E4M3");
        r.parts.push_back(p);
      }
      t[canon(base) + ".switch_mlp." + proj + ".weight"] = synth(std::move(r), {E, t0.shape[0], t0.shape[1]});
    }
    // hyper-connection down projections with the block inject appended
    for (auto& [c, dk] : inject) {
      if (dk.first.empty() || dk.second.empty()) bad(c, "input_mix_weight_down and block_inject_weight must come together");
      const TensorInfo &a = T.at(dk.first), &b = T.at(dk.second);
      if (a.dtype != "BF16" || b.dtype != "BF16" || a.shape.size() != 2 || b.shape.size() != 2 || a.shape[1] != b.shape[1])
        bad(c, "expected BF16 [R, K] + [hc, K]");
      Recipe r{Recipe::Concat, {{a, 0, a.shape[0]}, {b, 0, b.shape[0]}}, 1, a.shape[0] + b.shape[0], a.shape[1]};
      t[c] = synth(std::move(r), {a.shape[0] + b.shape[0], a.shape[1]});
    }
    // the n-gram table: equal row shards -> one table per head (sizes and offsets from the checkpoint)
    for (auto& [p, sh] : shards) {
      const std::string pe = p.substr(0, p.size() - std::string("ngram_embedding").size());  // ...ple_embedding.
      if (!T.count(pe + "ngram_heads_vocab_sizes") || !T.count(pe + "ngram_heads_offsets")) bad(p, "no ngram_heads_vocab_sizes / offsets");
      const auto sizes = read_i64(T.at(pe + "ngram_heads_vocab_sizes")), offs = read_i64(T.at(pe + "ngram_heads_offsets"));
      const int ns = (int)sh.size();
      const TensorInfo& s0 = T.at(sh.at(0));
      const int64_t R = s0.shape[0], W = s0.shape[1];
      for (int i = 0; i < ns; i++) {
        const TensorInfo& ti = T.at(sh.at(i));
        if (ti.shape != s0.shape || ti.dtype != s0.dtype) bad(sh.at(i), "n-gram shards differ in shape or dtype");
      }
      if (native && s0.dtype == "F8_E4M3") {  // the FP8 table as stored: read per row by PleTable (no synthesised heads)
        const std::string sk = p + ".weight_scale";
        if (!T.count(sk)) bad(sk, "FP8 n-gram table without a weight_scale");
        const TensorInfo& st = T.at(sk);
        NgramFp8 nf;
        if (st.dtype == "F32" && st.nbytes == 4) inner->read(st, &nf.scale);
        else if (st.dtype == "BF16" && st.nbytes == 2) { uint16_t h = 0; inner->read(st, &h); nf.scale = bf16_f(h); }
        else bad(sk, "FP8 n-gram table scale is not an F32 or BF16 scalar");
        if (!std::isfinite(nf.scale)) bad(sk, "not finite");
        nf.R = R, nf.W = W, nf.sizes = sizes, nf.offs = offs;
        for (int i = 0; i < ns; i++) {
          const TensorInfo& ti = T.at(sh.at(i));
          if (ti.fd < 0 || ti.nbytes != (size_t)(R * W)) bad(sh.at(i), "FP8 n-gram shard bytes");
          nf.shards.push_back(ti);
        }
        int64_t total = 0;
        for (size_t h = 0; h < sizes.size(); h++) {
          if (offs[h] != total) bad(pe + "ngram_heads_offsets", "offsets do not follow the sizes");
          total += sizes[h];
        }
        if (total > (int64_t)ns * R || total <= (int64_t)(ns - 1) * R) bad(p, "head sizes do not fit the shards");
        ng_fp8[canon(p)] = std::move(nf);
        n_fp8++;
        continue;
      }
      uint16_t ts = 0;
      if (s0.dtype == "F8_E4M3") {
        const std::string sk = p + ".weight_scale";
        if (!T.count(sk) || T.at(sk).dtype != "BF16" || T.at(sk).nbytes != 2) bad(sk, "FP8 n-gram table without a BF16 scalar weight_scale");
        inner->read(T.at(sk), &ts);
        n_fp8++;
      } else if (s0.dtype != "BF16") bad(sh.at(0), "n-gram shard is " + s0.dtype);
      int64_t total = 0;
      for (size_t h = 0; h < sizes.size(); h++) {
        if (offs[h] != total) bad(pe + "ngram_heads_offsets", "offsets do not follow the sizes");
        Recipe r{Recipe::Concat, {}, 1, sizes[h], W};
        r.tscale = ts;
        for (int64_t row = offs[h]; row < offs[h] + sizes[h];) {
          const int64_t i = row / R, r0 = row % R, n = std::min(R - r0, offs[h] + sizes[h] - row);
          if (i >= ns) bad(p, "head sizes exceed the shards' rows");
          r.parts.push_back({T.at(sh.at((int)i)), r0, n});
          row += n;
        }
        t[canon(p) + "." + std::to_string(h) + ".weight"] = synth(std::move(r), {sizes[h], W});
        total += sizes[h];
      }
      // mlx_lm _split_rows takes the heads in order and ignores rows past their sum (the last shard may be padded)
      if (total > (int64_t)ns * R || total <= (int64_t)(ns - 1) * R) bad(p, "head sizes (" + std::to_string(total) + " rows) do not fit " + std::to_string(ns) + " shards of " + std::to_string(R));
      fp8 = fp8 || ts;
    }
    fp8 = fp8 || n_fp8;
  }

  void read(const TensorInfo& ti, void* dst) const override {
    if (ti.fd >= 0) { inner->read(ti, dst); return; }
    const Recipe& r = rec.at((size_t)(-ti.fd - 1));
    uint16_t* out = (uint16_t*)dst;
    if (r.kind == Recipe::Concat) {
      size_t at = 0;  // elements written
      for (const Part& p : r.parts) {
        const int64_t W = p.ti.shape.back();
        const size_t n = (size_t)p.rows * W, es = p.ti.dtype == "F8_E4M3" ? 1 : 2;
        if (es == 2) {
          read_range(p.ti, (size_t)p.row0 * W * 2, n * 2, out + at);
        } else {  // FP8 n-gram rows: bf16(bf16(e4m3) * scale)
          std::vector<uint8_t> b(n);
          read_range(p.ti, (size_t)p.row0 * W, n, b.data());
          const float s = bf16_f(r.tscale);
          for (size_t i = 0; i < n; i++) out[at + i] = f_bf16(bf16_f(f_bf16(e4m3_f(b[i]))) * s);
        }
        at += n;
      }
      return;
    }
    // Experts: [E, N, K], one part per expert, in parallel
    const int64_t N = r.N, K = r.K;
    const Recipe* rp = &r;
    dispatch_apply((size_t)r.E, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t e) {
      const Part& p = rp->parts[e];
      uint16_t* o = out + e * (size_t)N * K;
      if (!p.has_scale) { read_range(p.ti, 0, (size_t)N * K * 2, o); return; }
      std::vector<uint8_t> b((size_t)N * K);
      std::vector<float> sc(p.scale.nbytes / 4);
      read_range(p.ti, 0, b.size(), b.data());
      read_range(p.scale, 0, p.scale.nbytes, sc.data());
      const int64_t bc = (K + 127) / 128;
      for (int64_t i = 0; i < N; i++)
        for (int64_t j = 0; j < K; j++)  // fp32 product of the exact bf16 decode and the block scale, then RNE to bf16
          o[i * K + j] = f_bf16(e4m3_f(b[i * K + j]) * sc[(i / 128) * bc + j / 128]);
    });
  }
  std::string id() const override { return inner->id() + (native ? "-qwen4hf1nv1" : "-qwen4hf1"); }
  std::string kind() const override {
    return std::string("safetensors+hf-qwen4") + (fp8 ? "+fp8" : "") + (native ? "+nvfp4 (routed experts and the n-gram table native)" : "");
  }
};

}  // namespace formats

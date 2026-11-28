// Load-time conversion as a TensorSource (refactor P28, loaders lane 28 Nov). ConvertedSource wraps a safetensors
// source and presents what a converted checkpoint would hold, so every loader above it is unchanged:
//   - HF names -> canonical (MLX) names (NameMap) with the value transforms that come with them (Sanitize: + 1 on the
//     zero-centred norms, conv1d shape);
//   - LOAD_QUANT / --quant a4|a8: every 2-D bf16 linear / embedding `X.weight` of the text model becomes MLX affine
//     `X.weight` (U32 codes) + `X.scales` + `X.biases` (bf16) at group 64, quantised with MLX's own rule
//     (affine.h: bytes equal mlx_vlm's conversion of the same weights), and config.json gains `quantization`.
// Synthesised tensors have fd < 0 and are produced in read(): a linear is quantised once (parallel over rows) when its
// first part is read and dropped after its third. Pass-through tensors read from the file as before.
// Exactness: the rename and sanitize are exact (they reproduce mlx_vlm's bf16 values); quantisation is LOSSY relative
// to the bf16 checkpoint and is only ever the named option LOAD_QUANT (in no preset).
#pragma once
#include <dispatch/dispatch.h>
#include <chrono>
#include <memory>
#include <mutex>
#include "source.h"
#include "affine.h"
#include "hf.h"

namespace formats {

struct ConvertedSource : TensorSource {
  struct Virt {
    enum Kind { Codes, Scales, Biases, PlusOne } kind;
    std::string prefix;  // canonical prefix (Codes/Scales/Biases) or canonical name (PlusOne)
    TensorInfo src;      // the source tensor (bf16 weight or norm)
  };
  struct Quant { std::vector<uint8_t> q; std::vector<uint16_t> s, b; int parts_read = 0; };

  std::unique_ptr<SafetensorsSource> inner;
  NameMap names;
  Sanitize sz;
  int bits = 0, gs = 64;
  std::vector<Virt> virt;
  mutable std::mutex mu;
  mutable std::map<std::string, std::shared_ptr<Quant>> live;
  mutable double conv_s = 0;
  mutable size_t conv_in = 0, conv_out = 0;
  mutable int conv_n = 0;
  size_t n_quant = 0, n_plus1 = 0, n_renamed = 0;

  // Which source tensors become affine linears: 2-D BF16 `.weight` of the text model whose rows are whole groups
  // (mlx_vlm's predicate: modules with to_quantized, weight.size % 64 == 0; the vision tower is not served here).
  bool quant_target(const std::string& c, const TensorInfo& ti) const {
    if (!bits || ti.dtype != "BF16" || ti.shape.size() != 2) return false;
    if (c.size() < 7 || c.compare(c.size() - 7, 7, ".weight") != 0) return false;
    if (c.rfind("vision_tower.", 0) == 0 || c.find(".vision_tower.") != std::string::npos) return false;
    return ti.shape[1] % gs == 0 && ti.shape[0] > 0;
  }

  ConvertedSource(std::unique_ptr<SafetensorsSource> in, const NameMap& nm, const Sanitize& s, int quant_bits, int group)
      : inner(std::move(in)), names(nm), sz(s), bits(quant_bits), gs(group) {
    dir = inner->dir;
    nocache = inner->nocache;
    cfg = inner->cfg;
    if (bits && !affine_supported(bits, gs)) { fprintf(stderr, "LOAD_QUANT: %d-bit group %d is not an MLX affine format\n", bits, gs); exit(1); }
    auto add = [&](const std::string& name, TensorInfo ti) {
      if (t.count(name)) { fprintf(stderr, "invalid checkpoint %s: %s appears twice after renaming\n", dir.c_str(), name.c_str()); exit(1); }
      t[name] = ti;
    };
    auto vt = [&](Virt v, std::string dtype, std::vector<int64_t> shape, size_t nbytes) {
      virt.push_back(v);
      return TensorInfo{-1 - (int)(virt.size() - 1), dtype, shape, 0, nbytes};
    };
    for (auto& [k, ti] : inner->t) {
      if (names.dropped(k)) continue;
      const std::string c = names.canonical(k);
      n_renamed += c != k;
      if (quant_target(c, ti)) {
        const std::string p = c.substr(0, c.size() - 7);
        const int64_t N = ti.shape[0], K = ti.shape[1];
        add(c, vt({Virt::Codes, p, ti}, "U32", {N, K * bits / 32}, (size_t)N * K * bits / 8));
        add(p + ".scales", vt({Virt::Scales, p, ti}, "BF16", {N, K / gs}, (size_t)N * (K / gs) * 2));
        add(p + ".biases", vt({Virt::Biases, p, ti}, "BF16", {N, K / gs}, (size_t)N * (K / gs) * 2));
        n_quant++;
      } else if (sz.adds_one(c) && ti.dtype == "BF16") {
        add(c, vt({Virt::PlusOne, c, ti}, ti.dtype, ti.shape, ti.nbytes));
        n_plus1++;
      } else {
        TensorInfo o = ti;
        if (sz.conv_moveaxis && o.shape.size() == 3 && o.shape[1] == 1 && c.size() > 13 &&
            c.compare(c.size() - 13, 13, "conv1d.weight") == 0)
          o.shape = {o.shape[0], o.shape[2], 1};  // [C, 1, k] -> [C, k, 1]: the same bytes
        add(c, o);
      }
    }
    if (bits) {
      json::Value q;
      q.type = json::Value::Obj;
      auto num = [](int v) { json::Value x; x.type = json::Value::Num; x.n = v; x.ll = v; x.exact = true; return x; };
      json::Value mode;
      mode.type = json::Value::Str;
      mode.s = "affine";
      q.o["group_size"] = num(gs);
      q.o["bits"] = num(bits);
      q.o["mode"] = mode;
      cfg.o["quantization"] = q;
      cfg.o["quantization_config"] = q;
    }
  }

  void read(const TensorInfo& ti, void* dst) const override {
    if (ti.fd >= 0) { inner->read(ti, dst); return; }
    const Virt& v = virt.at((size_t)(-1 - ti.fd));
    if (v.kind == Virt::PlusOne) {
      inner->read(v.src, dst);
      bf16_plus_one((uint16_t*)dst, ti.nbytes / 2);
      return;
    }
    std::shared_ptr<Quant> qz;
    {
      std::lock_guard<std::mutex> l(mu);
      auto it = live.find(v.prefix);
      if (it != live.end()) qz = it->second;
    }
    if (!qz) {
      qz = quantize(v.src);
      std::lock_guard<std::mutex> l(mu);
      live[v.prefix] = qz;
    }
    const void* from = v.kind == Virt::Codes ? (const void*)qz->q.data() : v.kind == Virt::Scales ? (const void*)qz->s.data()
                                                                                                   : (const void*)qz->b.data();
    memcpy(dst, from, ti.nbytes);
    std::lock_guard<std::mutex> l(mu);
    if (++qz->parts_read == 3) live.erase(v.prefix);
  }

  std::shared_ptr<Quant> quantize(const TensorInfo& w) const {
    auto t0 = std::chrono::steady_clock::now();
    const int64_t N = w.shape[0], K = w.shape[1];
    std::vector<uint16_t> src((size_t)N * K);
    inner->read(w, src.data());
    auto qz = std::make_shared<Quant>();
    qz->q.resize((size_t)N * K * bits / 8);
    qz->s.resize((size_t)N * (K / gs));
    qz->b.resize(qz->s.size());
    const int64_t chunk = 64, nchunks = (N + chunk - 1) / chunk;
    const uint16_t* sp = src.data();
    uint8_t* qp = qz->q.data();
    uint16_t *ssp = qz->s.data(), *bp = qz->b.data();
    const int bt = bits, g = gs;
    dispatch_apply((size_t)nchunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
      const int64_t r0 = (int64_t)c * chunk, rn = std::min<int64_t>(chunk, N - r0);
      affine_quantize_bf16(sp + (size_t)r0 * K, rn, (int)K, bt, g, qp + (size_t)r0 * K * bt / 8, ssp + (size_t)r0 * (K / g),
                           bp + (size_t)r0 * (K / g));
    });
    std::lock_guard<std::mutex> l(mu);
    conv_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    conv_in += src.size() * 2;
    conv_out += qz->q.size() + qz->s.size() * 4;
    conv_n++;
    return qz;
  }

  std::string id() const override { return inner->id(); }
  std::string kind() const override {
    return std::string("safetensors") + (names.identity() ? "" : "+" + names.name) + (bits ? "+affine" + std::to_string(bits) + "g" + std::to_string(gs) : "");
  }
  // One line for the start-up table (what was converted, how long it took).
  std::string summary() const {
    char b[512];
    snprintf(b, sizeof b,
             "load: %s: %zu tensors renamed (%s), %zu norms +1 (sanitize %s), %zu linears -> MLX affine %d-bit g%d (LOSSY: "
             "LOAD_QUANT): %d converted, %.2f GiB bf16 -> %.2f GiB in %.1f s",
             dir.c_str(), n_renamed, names.name.c_str(), n_plus1, sz.name.c_str(), n_quant, bits, gs, conv_n,
             conv_in / 1073741824.0, conv_out / 1073741824.0, conv_s);
    return b;
  }
};

}  // namespace formats

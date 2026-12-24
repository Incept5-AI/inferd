// Safetensors loader. Indexes every tensor across a checkpoint's shards and reads tensors
// (or row-concatenations of several) straight into Metal buffers with pread.
#pragma once
#include <set>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <regex>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <mach/mach.h>
#include <cerrno>
#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>
#include "backend/metal/gpu.h"
#include "core/json.h"
#include "core/config.h"
#include "formats/affine.h"
#include "formats/source.h"
#include "formats/convert.h"
#include "formats/gguf_qwen35.h"
#include "formats/qwen4_hf.h"
#include "formats/gguf_qwen4.h"
#include <dirent.h>

// A checkpoint as the loaders see it (refactor P17: a thin wrapper over a formats::TensorSource; today always a
// SafetensorsSource). The members the loaders and tools use (dir, nocache, t, config, the static helpers) are the
// source's own, by reference, so nothing above this changes.
struct Checkpoint {
  std::unique_ptr<formats::TensorSource> src;
  const std::string& dir;
  bool& nocache;
  std::map<std::string, TensorInfo>& t;
  json::Value& config;

  // quant: the LOAD_QUANT bits for this checkpoint; -1 (default) = the knob. The DFlash2 drafter passes 0: it
  // quantises its own bf16 linears (load_qlinear_bf16_q8), so LOAD_QUANT on it failed the load (0.5.0).
  explicit Checkpoint(const std::string& d, const formats::NameMap& m = formats::NameMap::mlx(), int quant = -1)
      : src(open(d, m, quant)), dir(src->dir), nocache(src->nocache), t(src->t), config(src->cfg), path0(d) {}
  // GGUF_NATIVE (Qwen4 GGUF only): the source whose native expert stacks the loaders read. The converted source's own
  // GGUF reader when there is one; after a conversion-cache hit (a safetensors entry without the experts) the GGUF is
  // opened again here, headers only. nullptr when the knob is off or the checkpoint is not a qwen4exp GGUF.
  std::string path0;
  mutable std::unique_ptr<formats::GgufQwen4Source> gq_reopen;
  const formats::GgufQwen4Source* gguf_native() const {
    const bool pack = formats::basalt::is_pack(path0);  // a Basalt pack: its experts and n-gram table are always native
    if (!pack && !knob::i(KN::GGUF_NATIVE)) return nullptr;
    if (auto* c = dynamic_cast<const formats::ConvertedSource*>(src.get()))
      if (auto* q = dynamic_cast<const formats::GgufQwen4Source*>(c->inner.get())) return q->native ? q : nullptr;
    if (pack) {
      if (!gq_reopen) gq_reopen = std::make_unique<formats::GgufQwen4Source>(path0);
      return gq_reopen.get();
    }
    const std::string gg = gguf_entry(path0);
    if (gg.empty() || gguf_arch(gg) != "qwen4exp") return nullptr;
    if (!gq_reopen) gq_reopen = std::make_unique<formats::GgufQwen4Source>(gg);
    return gq_reopen->native ? gq_reopen.get() : nullptr;
  }
  // An NVIDIA ModelOpt NVFP4 Qwen4 checkpoint (nvfp4-mac lane): the source whose native expert stacks and FP8 n-gram
  // table the loaders read (formats/qwen4_hf.h, `native`). The converted source's own reader when there is one; after a
  // conversion-cache hit (an entry without them) the checkpoint is opened again here, headers only. nullptr otherwise.
  mutable std::unique_ptr<formats::Qwen4HfSource> nv_reopen;
  mutable int nv_state = -1;  // -1 unknown, 0 none, 1 the converted source's, 2 nv_reopen
  const formats::Qwen4HfSource* nv_native() const {
    if (nv_state < 0) {
      nv_state = 0;
      if (auto* c = dynamic_cast<const formats::ConvertedSource*>(src.get()))
        if (auto* q = dynamic_cast<const formats::Qwen4HfSource*>(c->inner.get())) nv_state = q->native ? 1 : 0;
      if (!nv_state && qwen4_hf(path0)) {
        auto q = std::make_unique<formats::Qwen4HfSource>(path0);
        if (q->native) nv_reopen = std::move(q), nv_state = 2;
      }
    }
    if (nv_state == 1) return dynamic_cast<const formats::Qwen4HfSource*>(dynamic_cast<const formats::ConvertedSource*>(src.get())->inner.get());
    return nv_state == 2 ? nv_reopen.get() : nullptr;
  }
  // The source for a directory: the safetensors index as it is (today's path: an MLX checkpoint and no LOAD_QUANT),
  // or a ConvertedSource over it for an HF-named checkpoint (names + sanitize, exact) and / or LOAD_QUANT (lossy).
  static std::unique_ptr<formats::TensorSource> open(const std::string& d, const formats::NameMap& m, int quant = -1) {
    const int qb = quant >= 0 ? quant : knob::i(KN::LOAD_QUANT);
    // A .gguf file (llama.cpp): the qwen35 architecture, every tensor dequantised to bf16 (GgufQwen35Source), then
    // LOAD_QUANT's MLX re-quantisation on top when set (the default for machines where bf16 does not fit: load_plan).
    // A Basalt pack (formats/basalt.h): Qwen4 through the same map as a qwen4exp GGUF; its int8 linears go to MLX affine
    // 8 from their stored codes (affine_direct), the rest at its precision class as a GGUF's.
    const std::string gg = formats::basalt::is_pack(d) ? d : gguf_entry(d);
    if (!gg.empty() && (formats::basalt::is_pack(gg) || gguf_arch(gg) == "qwen4exp")) {
      // A Qwen4 GGUF (llama.cpp qwen4exp; split files included): every tensor dequantised to bf16 by the Qwen4 map,
      // then each linear re-quantised to MLX affine at its GGUF type's precision class (8: Q5_K and wider, F16/BF16;
      // 4: 4-bit types and below), group 64; LOAD_QUANT=8 instead takes every linear to 8 bits.
      auto gq = std::make_unique<formats::GgufQwen4Source>(gg);
      formats::GgufQwen4Source* raw = gq.get();
      std::function<int(const std::string&)> bf = [raw, qb](const std::string& c) { const int b = raw->bits_for(c); return b && qb == 8 ? 8 : b; };
      return finish_conv(std::make_unique<formats::ConvertedSource>(std::move(gq), formats::NameMap::mlx(), formats::Sanitize::none(),
                                                                     4, 64, bf), gg, true);
    }
    if (d.size() > 5 && d.compare(d.size() - 5, 5, ".gguf") == 0) {
      auto gq = std::make_unique<formats::GgufQwen35Source>(std::make_unique<formats::GgufSource>(d));
      return finish_conv(std::make_unique<formats::ConvertedSource>(std::move(gq), formats::NameMap::mlx(), formats::Sanitize::none(),
                                                                     qb, 64), d, true);
    }
    // Qwen4-35B-A3B in Qwen's own Hugging Face layout (Qwen/Qwen4-35B-A3B bf16, Qwen/Qwen4-35B-A3B-FP8): mlx_lm's
    // sanitize (qwen4_hf.h), then quantised at load to MLX affine at LOAD_QUANT bits, 8 when unset (the Qwen4 loaders
    // hold experts, the n-gram table and the hyper-connections only quantised). Conversion cache as for LOAD_QUANT.
    // LOAD_QUANT=4 is recipe B, never every linear at 4: Qwen4 at uniform 4-bit is far from the original (many-position
    // KL 0.26 vs bf16; the hyper-connections alone at 4 bits: 0.32). Recipe B keeps the hyper-connections, attention /
    // GDN / shared-expert / PLE key-value projections, embedding and head at 8 and takes the routed experts, the n-gram
    // table and the indexer to 4: KL 0.026, top-1 95.2% at 6,144 tokens (results/q4-kl-2026-12-04, recipes.py; floor 0.016).
    if (m.identity() && qwen4_hf(d)) {
      const int b = qb ? qb : 8;
      std::function<int(const std::string&)> bf;
      if (b == 4) bf = [](const std::string& c) { return qwen4_recipe_b(c); };
      return finish_conv(std::make_unique<formats::ConvertedSource>(std::make_unique<formats::Qwen4HfSource>(d), formats::NameMap::mlx(),
                                                                     formats::Sanitize::hf_qwen4(), b, 64, bf), d, false);
    }
    auto s = std::make_unique<formats::SafetensorsSource>(d, m);
    const bool hf = m.identity() && s->t.count("model.language_model.embed_tokens.weight");
    if (!qb && !hf) return s;
    if (qb) {  // LOAD_QUANT feeds the Qwen3.5-family loaders (load_qlinear*); other families read native formats only
      const json::Value& tc = s->cfg.has("text_config") ? s->cfg["text_config"] : s->cfg;
      const std::string mt = s->cfg["model_type"].s + " " + tc["model_type"].s;
      if (mt.find("qwen3") == std::string::npos) {
        fprintf(stderr, "LOAD_QUANT / --quant: only Qwen3.5 / 3.6 / 3.8 checkpoints convert at load (model_type: %s)\n", mt.c_str());
        exit(1);
      }
    }
    formats::NameMap nm = hf ? formats::NameMap::hf_qwen35() : formats::NameMap::mlx();
    if (hf) nm.drop = {"model.visual."};
    // Muse Glimmer in Meta's own layout (meta-models/Muse-Glimmer-1.5-30B) and Gemma-4 in Google's (google/gemma-4-31b-it):
    // mlx_vlm's sanitize only renames the dense weights (Glimmer's norms
    // are stored as the w of a 1 + w scale, which the Glimmer loader adds itself). Qwen's + 1 on top of that doubled
    // every norm: a bf16 start served garbage with no error (KL 4-10 vs mlx_vlm, glimmer15-2026-12-19).
    bool qwen_norms = hf;
    if (hf) {
      const json::Value& tc = s->cfg.has("text_config") ? s->cfg["text_config"] : s->cfg;
      const std::string mt = (s->cfg.has("model_type") ? s->cfg["model_type"].s : "") + " " + (tc.has("model_type") ? tc["model_type"].s : "");
      if (mt.find("muse_glimmer") != std::string::npos || mt.find("gemma4") != std::string::npos) qwen_norms = false;
    }
    const std::string dir = s->dir;
    return finish_conv(std::make_unique<formats::ConvertedSource>(std::move(s), nm, qwen_norms ? formats::Sanitize::hf_qwen35() : formats::Sanitize::none(), qb, 64), dir, false);
  }
  // A Qwen4 (model_type qwen4_moe) checkpoint in Hugging Face layout: its index names model.language_model.* tensors.
  static bool qwen4_hf(const std::string& d) {
    struct stat st;
    if (stat((d + "/config.json").c_str(), &st) != 0 || stat((d + "/model.safetensors.index.json").c_str(), &st) != 0) return false;
    try {
      json::Value c = json::parse(slurp(d + "/config.json"));
      const json::Value& tc = c.has("text_config") ? c["text_config"] : c;
      if (c["model_type"].s != "qwen4_moe" && tc["model_type"].s != "qwen4_moe") return false;
      json::Value ix = json::parse(slurp(d + "/model.safetensors.index.json"));
      return ix["weight_map"].has("model.language_model.embed_tokens.weight");
    } catch (...) {
      return false;
    }
  }
  // A GGUF entry point: the file itself, or in a directory holding .gguf files and no safetensors, the first shard
  // (sorted: <stem>-00001-of-0000n.gguf comes first). "" when d is neither.
  static std::string gguf_entry(const std::string& d) {
    if (d.size() > 5 && d.compare(d.size() - 5, 5, ".gguf") == 0) return d;
    DIR* dp = opendir(d.c_str());
    if (!dp) return "";
    std::vector<std::string> g;
    bool st = false;
    while (struct dirent* e = readdir(dp)) {
      const std::string n = e->d_name;
      if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) st = true;
      if (n.size() > 5 && n.compare(n.size() - 5, 5, ".gguf") == 0 && n.rfind("mtp-", 0) != 0) g.push_back(n);
    }
    closedir(dp);
    if (st || g.empty()) return "";
    std::sort(g.begin(), g.end());
    return d + "/" + g[0];
  }
  // Qwen4 recipe B (see open()): the 8-bit groups of results/q4-kl-2026-12-04/scripts/recipes.py, by canonical name.
  static int qwen4_recipe_b(const std::string& c) {
    // (+ the MTP head's fc_embedding / fc_hidden, 2 x 8 MiB at 8 bits: its draft quality, no change to the target's bytes)
    static const std::regex e8(R"(hyper_connection|self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.|shared_expert|\.ple\.(key_proj|value_proj)|embed_tokens|lm_head|^mtp\.fc_)");
    return std::regex_search(c, e8) ? 8 : 4;
  }
  static std::string gguf_arch(const std::string& f) {
    formats::GgufSource g(f);
    return g.cfg.has("general.architecture") ? g.cfg["general.architecture"].s : "";
  }
  static std::unique_ptr<formats::TensorSource> finish_conv(std::unique_ptr<formats::ConvertedSource> c, const std::string& dir, bool gguf) {
    const int qb = c->bits;
    // Conversion cache (LOAD_CACHE): a complete entry for this source + converter + target is read as a plain
    // checkpoint; otherwise write one when the estimated start-up is over the budget (only quantising loads: a rename
    // or norm + 1 costs nothing to redo).
    const int mode = knob::i(KN::LOAD_CACHE);
    struct Pf { formats::ConvertedSource* c; ~Pf() { if (c) c->start_prefetch(knob::i(KN::LOAD_PREFETCH), knob::strictf(KN::LOAD_PREFETCH_GIB)); } } pf{c.get()};
    if (!qb || mode == 0) return c;
    const std::string root = formats::ConvCache::root_for(dir), key = c->key(), cd = root + "/" + key;
    struct stat st;
    if (stat((cd + "/inferd.json").c_str(), &st) == 0) {
      json::Value man;
      try { man = json::parse(slurp(cd + "/inferd.json")); } catch (...) {}
      if (man["key"].type == json::Value::Str && man["key"].s == key) {
        auto h = std::make_unique<formats::SafetensorsSource>(cd);  // a cache hit converts nothing (pf.c cleared below)
        for (auto& u : man["unwritten"].a) h->t.erase(u.s);
        // A start with the MTP head (knob::mtp_head_wanted(), the config's own decision) needs every mtp.* tensor,
        // which an entry written by a start without it lists unwritten (or, before 0.6.5, never held): convert again,
        // and the entry is rewritten with them. The whole head, not "any mtp.*": a start without the head still reads
        // the head's two hc_norm weights (Qwen35::detect_norm_fold scans every layers.*.hc_norm, 0.7.0+), so a
        // qdump-written entry held 2 of the 70 and passed an "any" check, and the start died "MTP: no mtp.* tensors"
        // (0.7.1, results/convcache-mtp-2026-12-06). Starts without the head take the hit exactly as before.
        auto head_missing = [&] {
          for (auto it = c->t.lower_bound("mtp."); it != c->t.end() && it->first.rfind("mtp.", 0) == 0; ++it)
            if (!h->t.count(it->first)) return true;
          return false;
        };
        if (knob::mtp_head_wanted() && head_missing()) {
          fprintf(stderr, "load: conversion cache %s lacks the MTP head: converting again to add it\n", cd.c_str());
          // Close the entry's file before it is rewritten: SafetensorsSource never closes its descriptors, and an open
          // descriptor keeps the deleted file's blocks (a 32 GB M6, 9.5 GiB free: the rewrite ran out of space).
          std::set<int> fds;
          for (auto& [k, ti] : h->t) if (ti.fd >= 0) fds.insert(ti.fd);
          for (int fd : fds) close(fd);
        } else {
          pf.c = nullptr;
          utimes((cd + "/inferd.json").c_str(), nullptr);  // most recently used
          h->note = "load: " + dir + " -> conversion cache hit " + cd + " (" + std::to_string(formats::ConvCache::dir_bytes(cd) >> 20) +
                    " MiB, " + c->kind() + ")";
          return h;
        }
      }
    }
    size_t all = 0, conv = 0;
    for (auto& [k, ti] : c->inner->t) { all += ti.nbytes; if (ti.dtype == "BF16" && ti.shape.size() >= 2) conv += ti.nbytes; }
    if (gguf) all /= 3;  // a GGUF reads ~4-5 bits a value where the bf16 view counts 16
    // estimate: reads at 2.5 GB/s (the SanDisk studio volume) + quantising at ~4 GiB/s of bf16, pipelined (results/loaders-2026-11-28 s5c)
    const double est = all / 2.5e9 + conv / 1073741824.0 / 4.0;  // measured rates (load_plan: pipelined conversion)
    // Qwen4's n-gram (PLE) table is mapped from a file when it stays on the SSD (PLE_SSD=1, or auto: the table over a
    // quarter of RAM, e.g. every 32 GB Mac): a converted load has no file for it unless the cache is written, and the
    // start died "PLE: cannot map the n-gram table" on a cold 32 GB M6 (4 Dec 2026). Such a load always writes the cache.
    size_t ngram = 0;
    for (auto& [k, ti] : c->inner->t)
      if (k.find("ngram_embedding") != std::string::npos || k.find("per_layer_token_embd") != std::string::npos) ngram += ti.nbytes;
    uint64_t ram = 0; size_t rl = sizeof ram; sysctlbyname("hw.memsize", &ram, &rl, nullptr, 0);
    const int ple = knob::i(KN::PLE_SSD);
    const bool ple_file = ngram && (ple == 1 || (ple < 0 && ngram * (qb + 0.5) / 16.0 > ram / 4.0));
    if (mode == 1 || ple_file || est > knob::strictf(KN::LOAD_BUDGET_S)) {
      const bool writing = c->cache_begin(root);
      if (!writing) fprintf(stderr, "load: %s\n", c->cache_note.c_str());
      if (ple_file) {
        // the table is mapped from the cache file while the model loads, so the whole cache is written first (what
        // tools/ckpt_convert does), then the load reopens it as a cache hit
        if (!writing) {
          fprintf(stderr, "load: the Qwen4 n-gram table stays on the SSD (PLE_SSD) and is mapped from the conversion cache, "
                          "which could not be written (%s). Free the space (about %.0f GiB plus 8 GiB spare on the model's "
                          "volume, or LOAD_CACHE_DIR elsewhere) and start again\n",
                  c->cache_note.c_str(), conv / 1073741824.0 * (qb + 0.5) / 16.0);
          exit(1);
        }
        fprintf(stderr, "load: the n-gram table stays on the SSD: converting the whole checkpoint into the cache first\n");
        pf.c = nullptr;
        std::vector<uint8_t> buf;
        for (auto& [name, ti] : c->t) { buf.resize(ti.nbytes); c->read(ti, buf.data()); }
        c->cache_finish();
        static int depth = 0;  // the reopen must be a cache hit; never convert twice
        if (depth++) { fprintf(stderr, "load: the conversion cache written for the n-gram table did not reopen\n"); exit(1); }
        auto r = open(dir, formats::NameMap::mlx(), -1);
        depth--;
        return r;
      }
    }
    return c;
  }
  // After the model is built: completes a conversion-cache write (no-op otherwise).
  void finish_load() const {
    if (auto* c = dynamic_cast<const formats::ConvertedSource*>(src.get())) { c->stop_prefetch(); c->cache_finish(); }
  }
  // The start-up line of a converted load ("" for a plain one).
  std::string summary() const {
    auto* c = dynamic_cast<const formats::ConvertedSource*>(src.get());
    return c ? c->summary() : src->note;
  }
  Checkpoint(const Checkpoint&) = delete;
  Checkpoint& operator=(const Checkpoint&) = delete;

  static std::string slurp(const std::string& path) { return formats::SafetensorsSource::slurp(path); }
  static size_t dtype_size(const std::string& d) { return formats::SafetensorsSource::dtype_size(d); }
  static bool pread_all(int fd, void* dst, size_t n, size_t off) { return formats::SafetensorsSource::pread_all(fd, dst, n, off); }
  static bool cache_risky(uint64_t total, uint64_t ram, uint64_t avail) { return formats::SafetensorsSource::cache_risky(total, ram, avail); }
  static uint64_t free_bytes() { return formats::SafetensorsSource::free_bytes(); }
  static void read_direct(int fd, char* dst, size_t n, size_t off) { formats::SafetensorsSource::read_direct(fd, dst, n, off); }

  const TensorInfo& info(const std::string& name) const {
    auto it = t.find(name);
    if (it == t.end()) { fprintf(stderr, "missing tensor %s\n", name.c_str()); exit(1); }
    return it->second;
  }
  bool has(const std::string& name) const { return t.count(name) > 0; }

  // Every copy names its destination's capacity (Codex review 2026-11-03, R01: a self-consistent I64 [32] tensor read
  // into NGram::mult's 24 bytes was a 256-byte heap overflow). A tensor larger than the destination is a malformed
  // checkpoint: refused before anything is copied.
  void read_into(const TensorInfo& ti, void* dst, size_t cap) const {
    if (ti.nbytes > cap) {
      fprintf(stderr, "invalid checkpoint %s: a %s tensor of %zu bytes does not fit its %zu-byte destination\n", dir.c_str(),
              ti.dtype.c_str(), ti.nbytes, cap);
      exit(1);
    }
    src->read(ti, dst);
  }
  [[noreturn]] void reject(const std::string& name, const std::string& what) const {
    fprintf(stderr, "invalid checkpoint %s: tensor %s: %s\n", dir.c_str(), name.c_str(), what.c_str());
    exit(1);
  }
  // Dimension `axis` of a tensor that must have rank `rank`, in [lo, hi] (int-sized: loaders do int arithmetic on it).
  int dim(const std::string& name, int rank, int axis, int64_t lo = 1, int64_t hi = 1 << 30) const {
    auto& ti = info(name);
    if ((int)ti.shape.size() != rank) reject(name, "expected rank " + std::to_string(rank) + ", got " + std::to_string(ti.shape.size()));
    const int64_t v = ti.shape[axis];
    if (v < lo || v > hi) reject(name, "dimension " + std::to_string(axis) + " is " + std::to_string(v));
    return (int)v;
  }
  void need_dtype(const std::string& name, const char* dt) const {
    if (info(name).dtype != dt) reject(name, std::string("expected ") + dt + ", got " + info(name).dtype);
  }

  BufRef load(Gpu& g, const std::string& name) const {
    auto& ti = info(name);
    id<MTLBuffer> b = g.alloc(ti.nbytes);
    read_into(ti, b.contents, b.length);
    return BufRef(b);
  }
  // A 2-byte (bf16) vector of exactly `n` elements (norm weights and the like: kernels read n values, R01).
  BufRef load(Gpu& g, const std::string& name, int64_t n) const {
    auto& ti = info(name);
    if (ti.nbytes != (size_t)n * 2 || dtype_size(ti.dtype) != 2)
      reject(name, "expected " + std::to_string(n) + " 16-bit values, got " + ti.dtype + " of " + std::to_string(ti.nbytes) + " bytes");
    return load(g, name);
  }
  // A float tensor as bf16 (F32 sources are rounded; e.g. Qwen3.5-9B stores A_log in F32).
  BufRef load_bf16(Gpu& g, const std::string& name) const {
    auto& ti = info(name);
    if (ti.dtype != "F32") return load(g, name);
    std::vector<float> f(ti.nbytes / 4);
    read_into(ti, f.data(), f.size() * 4);
    id<MTLBuffer> b = g.alloc(f.size() * 2);
    uint16_t* d = (uint16_t*)b.contents;
    for (size_t i = 0; i < f.size(); i++) {
      uint32_t u; memcpy(&u, &f[i], 4);
      u += 0x7fff + ((u >> 16) & 1);
      d[i] = (uint16_t)(u >> 16);
    }
    return BufRef(b);
  }
};

// An affine-quantized (4- or 8-bit, group 64) linear layer [N, K]: one buffer holding [Wq | scales | biases].
struct QLinear {
  BufRef wq, s, b;
  int ldk = 0;     // a K-slice view (kslice_of): the full matrix's row length (MLX qmm only); 0 = K
  bool stile = false;    // WXA16T_STILE / WXA16T_64: scales and biases tile-major in the codes' tile order
  bool t64 = false;      // WXA16T_64: tile-major in 64-row tiles (a 32-row tail tile when N % 64 == 32)
  bool tiled = false;    // WXA16_TILED (prototype): 4-bit codes moved tile-major (kernels/linear/wxa16.metal); only wxa16t reads them
  uint8_t aqk = 0;       // AQ_EMU (pf082m experiment): 1 in_proj, 2 out_proj, 4 gate_up, 8 down, 16 lm_head
  bool no_a8 = false;    // QA8_SKIP / QA8_SKIP_EDGE (pf082m): this linear keeps bf16 activations where QA8 would take it
  bool flipped = false;  // W4A8/W8A8: values flipped in place to signed (4-bit q ^ 8, 8-bit q ^ 0x80); readers flip back
  BufRef r8, r8s;  // PF8 (large prefill steps): Hadamard-rotated int8 copy [N][K] and its per-row scales (kernels/linear/pf8.metal)
  int N = 0, K = 0, bits = 4;
  // FN_NATIVE_DEC: the parts of a widened (8-bit) fused linear at their native widths, for decode GEMVs (qmvs):
  // nat = each part's packed rows, segs = one int4 per part {row_end, bits, byte offset, group size}; nsegs 0 = none.
  BufRef nat, segs;
  int nsegs = 0;
  // FN_STILE (IDEAS #65): s / b copied tile-major, [N/8][K/64][8], for the decode GEMVs; st.buf nil = none.
  BufRef st, bt;
  // FN_STILE 2: st / bt hold each native part's scales at its own group size (segs[i].w: 64 or 128), segment-local
  // tiles [n_i/8][K/gs_i][8] one after another (qmvstn / qmvsthn); a group-128 part reads half the scale bytes.
  bool stn = false;
};

// Tile-major copies of a 4-/8-bit linear's scales and biases (FN_STILE): row n, group j at ((n / 8) * kg + j) * 8 + n % 8.
// Rows past N in the last tile stay zero (the GEMVs never read them).
inline void add_stile(Gpu& g, QLinear& q, bool native_groups = false) {
  if ((q.bits != 4 && q.bits != 8) || q.K % 64 || q.N < 8 || q.ldk) return;
  if (native_groups && q.nsegs && q.segs.buf != nil) {
    // Native-group copy (FN_STILE 2): only when some part is group 128 and every part is whole 8-row tiles.
    const int32_t* sg = q.segs.ptr<int32_t>();
    bool any128 = false, ok = true;
    for (int i = 0, st0 = 0; i < q.nsegs; st0 = sg[4 * i], i++) {
      const int n = sg[4 * i] - st0, gs = sg[4 * i + 3];
      if (n % 8 || (gs != 64 && gs != 128) || q.K % gs) ok = false;
      if (gs == 128) any128 = true;
    }
    if (ok && any128) {
      const int KG = q.K / 64;
      size_t tot = 0;
      for (int i = 0, st0 = 0; i < q.nsegs; st0 = sg[4 * i], i++) tot += (size_t)(sg[4 * i] - st0) * (q.K / sg[4 * i + 3]);
      id<MTLBuffer> buf = g.alloc(tot * 4);
      q.st = BufRef(buf, 0);
      q.bt = BufRef(buf, tot * 2);
      const uint16_t *S = q.s.ptr<uint16_t>(), *B = q.b.ptr<uint16_t>();
      uint16_t *ST = q.st.ptr<uint16_t>(), *BT = q.bt.ptr<uint16_t>();
      size_t off = 0;
      for (int i = 0, st0 = 0; i < q.nsegs; st0 = sg[4 * i], i++) {
        const int end = sg[4 * i], gs = sg[4 * i + 3], kg = q.K / gs, r64 = gs / 64;
        for (int n = st0; n < end; n++)
          for (int j = 0; j < kg; j++) {
            const int ln = n - st0;
            const size_t o = off + ((size_t)(ln / 8) * kg + j) * 8 + ln % 8;
            // the widened copy repeats a group-128 scale over its two 64-groups (load_qlinear_any): check, then keep one
            for (int t = 1; t < r64; t++)
              if (S[(size_t)n * KG + j * r64 + t] != S[(size_t)n * KG + j * r64] || B[(size_t)n * KG + j * r64 + t] != B[(size_t)n * KG + j * r64]) {
                fprintf(stderr, "FN_STILE 2: group-%d scales differ within a group\n", gs);
                exit(1);
              }
            ST[o] = S[(size_t)n * KG + j * r64];
            BT[o] = B[(size_t)n * KG + j * r64];
          }
        off += (size_t)(end - st0) * kg;
      }
      q.stn = true;
      return;
    }
  }
  const int N = q.N, kg = q.K / 64, NT = (N + 7) / 8;
  id<MTLBuffer> buf = g.alloc((size_t)NT * 8 * kg * 4);
  memset(buf.contents, 0, buf.length);
  q.st = BufRef(buf, 0);
  q.bt = BufRef(buf, (size_t)NT * 8 * kg * 2);
  const uint16_t *S = q.s.ptr<uint16_t>(), *B = q.b.ptr<uint16_t>();
  uint16_t *ST = q.st.ptr<uint16_t>(), *BT = q.bt.ptr<uint16_t>();
  for (int n = 0; n < N; n++)
    for (int j = 0; j < kg; j++) {
      const size_t o = ((size_t)(n / 8) * kg + j) * 8 + n % 8;
      ST[o] = S[(size_t)n * kg + j];
      BT[o] = B[(size_t)n * kg + j];
    }
}

// Output rows [lo, lo + n) of a linear, sharing its buffers (a view: nothing is copied or flipped again).
inline QLinear rows_of(const QLinear& q, int lo, int n) {
  if (q.tiled && (lo % (q.t64 ? 64 : 32) || (n % (q.t64 ? 64 : 32) && lo + n != q.N))) {
    fprintf(stderr, "rows_of: rows [%d, %d) of a %d-row tile-major linear are not tile-aligned\n", lo, lo + n, q.t64 ? 64 : 32);
    exit(1);
  }
  QLinear r = q;
  r.nsegs = 0;  // a row view has no native-width copy
  r.N = n;
  if (q.r8.buf != nil) { r.r8 = q.r8.at((size_t)lo * q.K); r.r8s = q.r8s.at((size_t)lo * 4); }
  if (q.bits == 16) { r.wq = q.wq.at((size_t)lo * q.K * 2); r.s = r.b = r.wq; return r; }
  r.wq = q.wq.at((size_t)lo * q.K * q.bits / 8);
  r.s = q.s.at((size_t)lo * (q.K / 64) * 2);
  r.b = q.b.at((size_t)lo * (q.K / 64) * 2);
  // a tile-major view starts on a whole tile ((lo / 8) * kg * 8 = lo * kg entries); otherwise none
  r.stn = false;
  if (q.st.buf != nil && !q.stn && lo % 8 == 0) { r.st = q.st.at((size_t)lo * (q.K / 64) * 2); r.bt = q.bt.at((size_t)lo * (q.K / 64) * 2); }
  else r.st = r.bt = BufRef();
  return r;
}

// Input columns [k0, k0 + kn) of a 4-bit/8-bit linear (k0, kn multiples of 64): a view only MLX's qmm reads (its rows
// keep the full matrix's length, `ldk`). The GPU's share of an FFN split with the Neural Engine (src/ane.h).
inline QLinear kslice_of(const QLinear& q, int k0, int kn) {
  QLinear r = q;
  r.nsegs = 0;
  r.ldk = q.ldk ? q.ldk : q.K;
  r.st = r.bt = BufRef();
  r.stn = false;
  r.K = kn;
  if (q.tiled) {  // 32-row tiles (WXA16_TILED): group g of a tile at g * 1 KB, its scales at g * 32 when tile-major; qmmt only
    if (q.t64 || q.ldk || k0 % 64) { fprintf(stderr, "kslice_of: K-slices of 64-row tiles or of a slice are not supported\n"); exit(1); }
    r.wq = q.wq.at((size_t)k0 / 64 * 1024);
    r.s = q.s.at((size_t)k0 / 64 * (q.stile ? 32 : 1) * 2);
    r.b = q.b.at((size_t)k0 / 64 * (q.stile ? 32 : 1) * 2);
    return r;
  }
  r.wq = q.wq.at((size_t)k0 * q.bits / 8);
  r.s = q.s.at((size_t)k0 / 64 * 2);
  r.b = q.b.at((size_t)k0 / 64 * 2);
  return r;
}

// Load several quantized linears that share K as one fused [sum N, K] layer (rows concatenated).
inline QLinear load_qlinear(Gpu& g, const Checkpoint& ck, const std::vector<std::string>& prefixes) {
  QLinear q;
  if (ck.info(prefixes[0] + ".weight").dtype == "BF16") {
    // Unquantized checkpoint: bits = 16, wq holds the bf16 rows [N, K] (s, b unused).
    q.bits = 16;
    size_t bytes = 0;
    for (auto& p : prefixes) {
      auto& w = ck.info(p + ".weight");
      const int n = ck.dim(p + ".weight", 2, 0), k = ck.dim(p + ".weight", 2, 1);
      if (w.dtype != "BF16" || (q.K && q.K != k)) { fprintf(stderr, "fused bf16 mismatch at %s\n", p.c_str()); exit(1); }
      if (q.N > (1 << 30) - n) ck.reject(p + ".weight", "fused rows overflow");
      q.K = k;
      q.N += n;
      bytes += w.nbytes;
    }
    q.wq = BufRef(g.alloc(bytes));
    size_t o = 0;
    for (auto& p : prefixes) {
      auto& w = ck.info(p + ".weight");
      ck.read_into(w, q.wq.ptr<char>() + o, bytes - o);
      o += w.nbytes;
    }
    q.s = q.b = q.wq;
    return q;
  }
  size_t wq_bytes = 0, s_bytes = 0;
  for (auto& p : prefixes) {
    auto& w = ck.info(p + ".weight");
    if (w.dtype != "U32") { fprintf(stderr, "%s: expected quantized U32 weights, got %s\n", p.c_str(), w.dtype.c_str()); exit(1); }
    auto &sc = ck.info(p + ".scales"), &bi = ck.info(p + ".biases");
    if (w.shape.size() != 2 || sc.shape.size() != 2 || sc.shape[1] < 1 || sc.shape[0] != w.shape[0] ||
        bi.shape != sc.shape || bi.nbytes != sc.nbytes) {
      fprintf(stderr, "%s: weight/scales/biases shapes do not match a group-64 quantized [N, K]\n", p.c_str());
      exit(1);
    }
    // The kernels read scales and biases as bf16 (R01: only byte lengths and shapes were checked).
    ck.need_dtype(p + ".scales", "BF16");
    ck.need_dtype(p + ".biases", "BF16");
    const int n = ck.dim(p + ".weight", 2, 0), wk = ck.dim(p + ".weight", 2, 1), G = ck.dim(p + ".scales", 2, 1, 1, (1 << 30) / 64);
    // group 64: K from the scales, bits from how many K values each uint32 row packs
    int K = G * 64, bits = (int)((int64_t)wk * 32 / K);
    if ((bits != 4 && bits != 8) || (int64_t)wk * 32 != (int64_t)K * bits) {
      fprintf(stderr, "%s: unsupported %d-bit weights\n", p.c_str(), bits);
      exit(1);
    }
    if (q.K && (q.K != K || q.bits != bits)) { fprintf(stderr, "fused K/bits mismatch at %s\n", p.c_str()); exit(1); }
    if (q.N > (1 << 30) - n) ck.reject(p + ".weight", "fused rows overflow");
    q.K = K;
    q.bits = bits;
    q.N += n;
    wq_bytes += w.nbytes;
    s_bytes += ck.info(p + ".scales").nbytes;
  }
  id<MTLBuffer> buf = g.alloc(wq_bytes + 2 * s_bytes);
  q.wq = BufRef(buf, 0);
  q.s = BufRef(buf, wq_bytes);
  q.b = BufRef(buf, wq_bytes + s_bytes);
  size_t ow = 0, os = 0;
  for (auto& p : prefixes) {
    auto& w = ck.info(p + ".weight");
    auto& s = ck.info(p + ".scales");
    auto& b = ck.info(p + ".biases");
    ck.read_into(w, q.wq.ptr<char>() + ow, wq_bytes - ow);
    ck.read_into(s, q.s.ptr<char>() + os, s_bytes - os);
    ck.read_into(b, q.b.ptr<char>() + os, s_bytes - os);
    ow += w.nbytes;
    os += s.nbytes;
  }
  return q;
}

static inline float bf16_to_f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t f_to_bf16(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);  // round to nearest even
  return (uint16_t)(u >> 16);
}

// Load bf16 linears [N_i, K] and quantize them (rows concatenated) to MLX affine 8-bit (or 4-bit), group 64, with
// MLX's own rule (src/formats/affine.h: the bytes mx.quantize / mlx_lm convert give; PLAN known issue #17, 28 Nov: the
// earlier min/max rule here differed). Used by the DFlash2 drafter and the GLM-5.3 MTP head: drafts only.
inline QLinear load_qlinear_bf16_q8(Gpu& g, const Checkpoint& ck, const std::vector<std::string>& names, int bits = 8) {
  QLinear q;
  q.bits = bits;
  if (bits != 4 && bits != 8) { fprintf(stderr, "%s: %d-bit quantization is not supported\n", names[0].c_str(), bits); exit(1); }
  for (auto& n : names) {
    auto& t = ck.info(n);
    if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[1] % 64) {
      fprintf(stderr, "%s: expected a 2-D BF16 tensor with K a multiple of 64\n", n.c_str());
      exit(1);
    }
    const int rows = ck.dim(n, 2, 0), k = ck.dim(n, 2, 1);
    if (q.K && q.K != k) { fprintf(stderr, "fused K mismatch at %s\n", n.c_str()); exit(1); }
    if (q.N > (1 << 30) - rows) ck.reject(n, "fused rows overflow");
    q.K = k;
    q.N += rows;
  }
  size_t wq_bytes = (size_t)q.N * q.K * bits / 8, s_bytes = (size_t)q.N * (q.K / 64) * 2;
  id<MTLBuffer> buf = g.alloc(wq_bytes + 2 * s_bytes);
  q.wq = BufRef(buf, 0);
  q.s = BufRef(buf, wq_bytes);
  q.b = BufRef(buf, wq_bytes + s_bytes);
  uint8_t* W = q.wq.ptr<uint8_t>();
  uint16_t *S = q.s.ptr<uint16_t>(), *Bz = q.b.ptr<uint16_t>();
  size_t row = 0;
  for (auto& n : names) {
    auto& t = ck.info(n);
    std::vector<uint16_t> src((size_t)t.shape[0] * q.K);
    ck.read_into(t, src.data(), src.size() * 2);
    int rows = (int)t.shape[0], K = q.K;
    const uint16_t* srcp = src.data();
    const size_t R0 = row;
    dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
      const size_t R = R0 + r;
      formats::affine_quantize_bf16(srcp + r * K, 1, K, bits, 64, W + R * K * bits / 8, S + R * (K / 64), Bz + R * (K / 64));
    });
    row += rows;
  }
  return q;
}

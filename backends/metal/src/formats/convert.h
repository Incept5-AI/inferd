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
#include <sys/mman.h>
#include <sys/mount.h>
#include <set>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <thread>
#include <memory>
#include <mutex>
#include "source.h"
#include "affine.h"
#include "hf.h"

namespace formats {

// A JSON writer for the cache's config.json and manifest (core/json.h only parses).
inline void json_dump(const json::Value& v, std::string& o) {
  switch (v.type) {
    case json::Value::Null: o += "null"; break;
    case json::Value::Bool: o += v.b ? "true" : "false"; break;
    case json::Value::Num: {
      char b[40];
      if (v.exact) snprintf(b, sizeof b, "%lld", (long long)v.ll);
      else if (v.uexact) snprintf(b, sizeof b, "%llu", v.ull);
      else snprintf(b, sizeof b, "%.17g", v.n);
      o += b;
      break;
    }
    case json::Value::Str:
      o += '"';
      for (unsigned char c : v.s) {
        if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += (char)c;
      }
      o += '"';
      break;
    case json::Value::Arr:
      o += '[';
      for (size_t i = 0; i < v.a.size(); i++) { if (i) o += ','; json_dump(v.a[i], o); }
      o += ']';
      break;
    case json::Value::Obj: {
      o += '{';
      bool first = true;
      for (auto& [k, x] : v.o) {
        if (!first) o += ',';
        first = false;
        json::Value ks; ks.type = json::Value::Str; ks.s = k;
        json_dump(ks, o);
        o += ':';
        json_dump(x, o);
      }
      o += '}';
      break;
    }
  }
}

// The conversion cache (LOAD_CACHE): a converted load's tensors written once as an MLX-layout checkpoint
// (<root>/<key>/model.safetensors + config.json, then inferd.json last), so the next start reads it through the plain
// safetensors path. root = LOAD_CACHE_DIR or <model dir>/../.inferd-cache (the model's volume). A directory without
// inferd.json is a partial write and is never used (it is removed on the next write).
struct ConvCache {
  static constexpr int kVersion = 1;  // bump when a converter's output bytes change
  static std::string root_for(const std::string& model_dir) {
    if (const char* d = knob::raw(KN::LOAD_CACHE_DIR); d && *d) return d;
    std::string m = model_dir;
    while (m.size() > 1 && m.back() == '/') m.pop_back();
    return m.substr(0, m.rfind('/')) + "/.inferd-cache";
  }
  static uint64_t dir_bytes(const std::string& d) {
    uint64_t n = 0;
    if (DIR* dp = opendir(d.c_str())) {
      while (dirent* de = readdir(dp)) {
        struct stat st;
        if (de->d_name[0] != '.' && stat((d + "/" + de->d_name).c_str(), &st) == 0) n += (uint64_t)st.st_blocks * 512;
      }
      closedir(dp);
    }
    return n;
  }
  static void rm_rf(const std::string& d) {
    if (DIR* dp = opendir(d.c_str())) {
      while (dirent* de = readdir(dp)) if (de->d_name[0] != '.') unlink((d + "/" + de->d_name).c_str());
      closedir(dp);
    }
    rmdir(d.c_str());
  }
  // Make room for `need` bytes under the quota by removing the least recently used complete entries other than
  // `keep`, and every partial one. Returns false (and says why in *why) when it cannot.
  static bool make_room(const std::string& root, const std::string& keep, uint64_t need, std::string* why) {
    const double quota = knob::strictf(KN::LOAD_CACHE_GIB) * 1073741824.0;
    struct E { std::string d; double t; uint64_t n; };
    std::vector<E> es;
    uint64_t used = 0;
    if (DIR* dp = opendir(root.c_str())) {
      while (dirent* de = readdir(dp)) {
        std::string n = de->d_name;
        if (n[0] == '.' || n == keep) continue;
        std::string d = root + "/" + n;
        struct stat st;
        if (stat((d + "/inferd.json").c_str(), &st) != 0) { rm_rf(d); continue; }  // partial
        uint64_t b = dir_bytes(d);
        used += b;
        es.push_back({d, (double)st.st_atimespec.tv_sec, b});
      }
      closedir(dp);
    }
    std::sort(es.begin(), es.end(), [](const E& a, const E& b) { return a.t < b.t; });
    for (size_t i = 0; used + need > quota && i < es.size(); i++) { rm_rf(es[i].d); used -= es[i].n; }
    if (used + need > quota) { *why = "over the LOAD_CACHE_GIB quota"; return false; }
    struct statfs fs;
    if (statfs(root.c_str(), &fs) != 0) { *why = std::string("statfs: ") + strerror(errno); return false; }
    // The entry being rewritten (`keep`: same key; cache_begin removes it next) frees its own space: an MTP start that
    // adds the head to a full-size entry on a nearly full disk (a 32 GB Mac maps its n-gram table from this cache).
    struct stat kst;
    const std::string kd = root + "/" + keep;
    const uint64_t avail = (uint64_t)fs.f_bavail * fs.f_bsize + (stat(kd.c_str(), &kst) == 0 ? dir_bytes(kd) : 0);
    if (avail < need + (8ull << 30)) {
      char b[128];
      snprintf(b, sizeof b, "%.1f GiB free on the cache volume, %.1f needed + 8 spare", avail / 1073741824.0, need / 1073741824.0);
      *why = b;
      return false;
    }
    return true;
  }
};

struct ConvertedSource : TensorSource {
  static constexpr int kVirt0 = -(1 << 28);  // this source's synthesised tensors: fd <= kVirt0 (an inner source may use -1, -2, ...)
  struct Virt {
    enum Kind { Codes, Scales, Biases, PlusOne } kind;
    std::string prefix;  // canonical prefix (Codes/Scales/Biases) or canonical name (PlusOne)
    TensorInfo src;      // the source tensor (bf16 weight or norm)
    int bits = 0;        // Codes/Scales/Biases: this linear's affine width (the source's precision class under bits_fn)
  };
  struct Quant { std::vector<uint8_t> q; std::vector<uint16_t> s, b; int parts_read = 0; size_t bytes() const { return q.size() + 4 * s.size(); } };

  std::unique_ptr<TensorSource> inner;
  NameMap names;
  Sanitize sz;
  int bits = 0, gs = 64;
  // Per-tensor widths (GGUF Qwen4, 4 Dec): canonical name -> affine bits (0: not quantised). When set, it decides
  // which tensors are linears (2-D, or 3-D expert stacks [E, N, K]) and at what width; `bits` is then the default
  // width written to config.json, every other width as a per-prefix entry (MLX's mixed-precision format).
  std::function<int(const std::string&)> bits_fn;
  std::map<std::string, int> pbits;  // prefix -> width (bits_fn loads)
  std::string mix_sig;               // the width mix, for the cache key
  std::vector<Virt> virt;
  mutable std::mutex mu;
  mutable std::map<std::string, std::shared_ptr<Quant>> live;
  // Pipelined conversion (LOAD_PREFETCH workers, loaders lane 28 Nov): workers convert linears ahead of the loader, in
  // the order it reads them (embedding and head, then layer by layer), while it copies earlier ones into GPU buffers.
  // At most LOAD_PREFETCH_GIB of finished-but-unread output is held; a linear the loader asks for before a worker
  // reached it is converted on the loader's thread. Each linear is converted exactly once, by the same function, so
  // the bytes do not depend on who converted it or when.
  mutable std::condition_variable cv;
  mutable std::set<std::string> busy, done_pf;  // being converted / consumed (never converted again)
  mutable size_t ready_bytes = 0;
  size_t pf_budget = 0;
  std::vector<std::pair<std::string, TensorInfo>> pf_order;  // prefix, source weight
  mutable size_t pf_next = 0;
  mutable bool pf_stop = false;
  mutable std::vector<std::thread> pf_threads;
  mutable std::chrono::steady_clock::time_point pf_t0;
  mutable double pf_wall = 0;
  int pf_workers = 0;
  mutable double conv_s = 0;
  mutable size_t conv_in = 0, conv_out = 0;
  mutable int conv_n = 0;
  size_t n_quant = 0, n_plus1 = 0, n_renamed = 0;
  // conversion cache (write side; the read side is Checkpoint::open finding a complete entry)
  std::string cache_key, cache_dir;
  mutable std::string cache_note;
  mutable int cache_fd = -1;
  mutable std::map<std::string, size_t> cache_off;  // canonical name -> absolute offset in the cache file
  mutable std::set<std::string> cache_written;
  size_t cache_bytes = 0;

  // Which source tensors become affine linears: 2-D BF16 `.weight` of the text model whose rows are whole groups
  // (mlx_vlm's predicate: modules with to_quantized, weight.size % 64 == 0; the vision tower is not served here).
  int target_bits(const std::string& c, const TensorInfo& ti) const {
    if (!bits_fn) return quant_target(c, ti) ? bits : 0;
    if (ti.dtype != "BF16" || (ti.shape.size() != 2 && ti.shape.size() != 3)) return 0;
    if (c.size() < 7 || c.compare(c.size() - 7, 7, ".weight") != 0) return 0;
    if (c.find("vision_tower.") != std::string::npos || ti.shape.back() % gs) return 0;
    if (sz.keeps_bf16(c)) return 0;  // the Qwen4 MoE router stays bf16 at any width
    if (ti.shape.size() == 3 && c.find(".switch_mlp.") == std::string::npos) return 0;  // 3-D: expert stacks only
    return bits_fn(c);
  }
  // Also 3-D bf16 expert stacks [E, N, K] under `.switch_mlp.` (Qwen4 HF loads, qwen4_hf.h), quantised row by row as
  // [E * N, K] (mlx's rule is per row of K), and never a name the sanitize keeps in bf16 (Qwen4: the MoE router).
  bool quant_target(const std::string& c, const TensorInfo& ti) const {
    const bool stack = ti.shape.size() == 3 && c.find(".switch_mlp.") != std::string::npos;
    if (!bits || ti.dtype != "BF16" || (ti.shape.size() != 2 && !stack)) return false;
    if (c.size() < 7 || c.compare(c.size() - 7, 7, ".weight") != 0) return false;
    if (c.rfind("vision_tower.", 0) == 0 || c.find(".vision_tower.") != std::string::npos) return false;
    if (sz.keeps_bf16(c)) return false;
    return ti.shape.back() % gs == 0 && ti.shape[0] > 0;
  }

  ConvertedSource(std::unique_ptr<TensorSource> in, const NameMap& nm, const Sanitize& s, int quant_bits, int group,
                  std::function<int(const std::string&)> per_tensor = nullptr)
      : inner(std::move(in)), names(nm), sz(s), bits(quant_bits), gs(group), bits_fn(std::move(per_tensor)) {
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
      return TensorInfo{kVirt0 - (int)(virt.size() - 1), dtype, shape, 0, nbytes};
    };
    for (auto& [k, ti] : inner->t) {
      if (names.dropped(k)) continue;
      const std::string c = names.canonical(k);
      n_renamed += c != k;
      if (const int tb = target_bits(c, ti)) {
        if (!affine_supported(tb, gs)) { fprintf(stderr, "convert: %d-bit group %d is not an MLX affine format (%s)\n", tb, gs, c.c_str()); exit(1); }
        const std::string p = c.substr(0, c.size() - 7);
        const int64_t K = ti.shape.back();
        std::vector<int64_t> lead(ti.shape.begin(), ti.shape.end() - 1);
        int64_t N = 1;
        for (auto d : lead) N *= d;
        auto shp = [&](int64_t last) { auto v = lead; v.push_back(last); return v; };
        add(c, vt({Virt::Codes, p, ti, tb}, "U32", shp(K * tb / 32), (size_t)N * K * tb / 8));
        add(p + ".scales", vt({Virt::Scales, p, ti, tb}, "BF16", shp(K / gs), (size_t)N * (K / gs) * 2));
        add(p + ".biases", vt({Virt::Biases, p, ti, tb}, "BF16", shp(K / gs), (size_t)N * (K / gs) * 2));
        pbits[p] = tb;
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
    if (bits_fn) {  // the default width is the most common one by bytes; the rest per prefix, as MLX writes a mix
      std::map<int, size_t> by;
      for (auto& v : virt) if (v.kind == Virt::Codes) by[v.bits] += v.src.nbytes;
      int best = bits;
      size_t mx = 0;
      for (auto& [b, n] : by) if (n > mx) { mx = n; best = b; }
      bits = best > 0 ? best : 4;
      // (the MTP head's prefixes left out: a start without MTP reads the same entry as before 0.6.5, and a start with
      // MTP converts again when the entry lacks them; weights.h finish_conv)
      for (auto& [p, b] : pbits)
        if (p.rfind("mtp.", 0) != 0) mix_sig += p + ":" + std::to_string(b) + ";";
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
      for (auto& [p, b] : pbits) {
        if (b == bits) continue;
        json::Value e;
        e.type = json::Value::Obj;
        e.o["group_size"] = num(gs);
        e.o["bits"] = num(b);
        q.o[p] = e;
      }
      cfg.o["quantization"] = q;
      cfg.o["quantization_config"] = q;
    }
  }

  void read(const TensorInfo& ti, void* dst) const override {
    read_conv(ti, dst);
    if (cache_fd >= 0) cache_put(ti, dst);
  }
  void read_conv(const TensorInfo& ti, void* dst) const {
    if (ti.fd > kVirt0) { inner->read(ti, dst); return; }  // the inner source's own (a file, or its own synthesised fd < 0)
    const Virt& v = virt.at((size_t)(kVirt0 - ti.fd));
    if (v.kind == Virt::PlusOne) {
      inner->read(v.src, dst);
      bf16_plus_one((uint16_t*)dst, ti.nbytes / 2);
      return;
    }
    std::shared_ptr<Quant> qz;
    bool mine = false;
    {
      std::unique_lock<std::mutex> l(mu);
      cv.wait(l, [&] { return live.count(v.prefix) || !busy.count(v.prefix); });  // a worker has it in hand: wait
      auto it = live.find(v.prefix);
      if (it != live.end()) qz = it->second;
      else { busy.insert(v.prefix); mine = true; }
    }
    if (mine) {
      qz = quantize(v.src, v.bits ? v.bits : bits);
      std::lock_guard<std::mutex> l(mu);
      busy.erase(v.prefix);
      live[v.prefix] = qz;
      ready_bytes += qz->bytes();
      cv.notify_all();
    }
    const void* from = v.kind == Virt::Codes ? (const void*)qz->q.data() : v.kind == Virt::Scales ? (const void*)qz->s.data()
                                                                                                   : (const void*)qz->b.data();
    memcpy(dst, from, ti.nbytes);
    std::lock_guard<std::mutex> l(mu);
    if (++qz->parts_read == 3) {
      live.erase(v.prefix);
      done_pf.insert(v.prefix);
      ready_bytes -= qz->bytes();
      cv.notify_all();
    }
  }

  // Start `workers` prefetch threads (0: none). Order: the loader's (Qwen35: embed, head, then layers in order; within
  // a layer by name, which the window covers whatever the loader's own order is).
  void start_prefetch(int workers, double budget_gib) {
    pf_workers = workers;
    if (!bits || workers <= 0) return;
    pf_budget = (size_t)(budget_gib * 1073741824.0);
    std::vector<std::pair<std::pair<long, std::string>, std::pair<std::string, TensorInfo>>> o;
    for (auto& v : virt)
      if (v.kind == Virt::Codes) {
        long layer = -1;
        const size_t at = v.prefix.find("layers.");
        if (at != std::string::npos) layer = atol(v.prefix.c_str() + at + 7);
        if (v.prefix.rfind("mtp.", 0) == 0) layer = 1L << 30;  // read last, if at all
        o.push_back({{layer, v.prefix}, {v.prefix, v.src}});
      }
    std::sort(o.begin(), o.end(), [](auto& a, auto& b) { return a.first < b.first; });
    for (auto& e : o) pf_order.push_back(e.second);
    pf_t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < workers; i++) pf_threads.emplace_back([this] { prefetch_loop(); });
  }
  void prefetch_loop() const {
    for (;;) {
      std::pair<std::string, TensorInfo> job;
      {
        std::unique_lock<std::mutex> l(mu);
        cv.wait(l, [&] { return pf_stop || pf_next >= pf_order.size() || ready_bytes < pf_budget; });
        while (pf_next < pf_order.size() && (busy.count(pf_order[pf_next].first) || live.count(pf_order[pf_next].first) ||
                                             done_pf.count(pf_order[pf_next].first)))
          pf_next++;
        if (pf_stop || pf_next >= pf_order.size()) return;
        job = pf_order[pf_next++];
        busy.insert(job.first);
      }
      auto qz = quantize(job.second, pbits.count(job.first) ? pbits.at(job.first) : bits);
      std::lock_guard<std::mutex> l(mu);
      busy.erase(job.first);
      live[job.first] = qz;
      ready_bytes += qz->bytes();
      pf_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - pf_t0).count();
      cv.notify_all();
    }
  }
  void stop_prefetch() const {
    {
      std::lock_guard<std::mutex> l(mu);
      pf_stop = true;
    }
    cv.notify_all();
    for (auto& t : pf_threads) t.join();
    pf_threads.clear();
  }
  ~ConvertedSource() override { stop_prefetch(); }

  std::shared_ptr<Quant> quantize(const TensorInfo& w, int bits) const {
    auto t0 = std::chrono::steady_clock::now();
    const int64_t K = w.shape.back();
    int64_t N = 1;
    for (size_t i = 0; i + 1 < w.shape.size(); i++) N *= w.shape[i];
    auto qz = std::make_shared<Quant>();
    qz->q.resize((size_t)N * K * bits / 8);
    qz->s.resize((size_t)N * (K / gs));
    qz->b.resize(qz->s.size());
    if (inner->affine_direct(w, bits, gs, qz->q.data(), qz->s.data(), qz->b.data())) {  // stored codes, no bf16 round trip
      std::lock_guard<std::mutex> l(mu);
      conv_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      conv_out += qz->q.size() + qz->s.size() * 4;
      conv_n++;
      return qz;
    }
    std::vector<uint16_t> src((size_t)N * K);
    inner->read(w, src.data());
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

  // Cache key: the source's content id, the converter version and every choice that changes the stored bytes.
  std::string key() const {
    char b[96];
    snprintf(b, sizeof b, "c%d-%s-%s-a%dg%d", ConvCache::kVersion, names.name.c_str(), sz.name.c_str(), bits, gs);
    std::string k = inner->id().substr(0, 16) + "-" + b;
    if (!mix_sig.empty()) {  // a per-tensor width mix: its digest, so another mix never reads this entry
      unsigned char h[CC_SHA256_DIGEST_LENGTH];
      CC_SHA256(mix_sig.data(), (CC_LONG)mix_sig.size(), h);
      char x[17];
      for (int i = 0; i < 8; i++) snprintf(x + 2 * i, 3, "%02x", h[i]);
      k += "-mix" + std::string(x);
    }
    return k;
  }
  // Start writing the cache: one safetensors file laid out for every tensor of this index (vision tower excluded),
  // filled as the loaders read. False (with cache_note saying why) when it cannot be written.
  bool cache_begin(const std::string& root) {
    cache_key = key();
    std::string hdr = "{", why;
    size_t off = 0;
    std::vector<std::pair<std::string, const TensorInfo*>> plan;
    for (auto& [k, ti] : t) {
      if (k.find("vision_tower.") != std::string::npos) continue;
      plan.push_back({k, &ti});
    }
    for (auto& [k, ti] : plan) {
      std::string sh;
      for (auto d : ti->shape) sh += (sh.empty() ? "" : ",") + std::to_string(d);
      hdr += (hdr.size() > 1 ? "," : "") + std::string("\"") + k + "\":{\"dtype\":\"" + ti->dtype + "\",\"shape\":[" + sh +
             "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + ti->nbytes) + "]}";
      off += ti->nbytes;
    }
    hdr += "}";
    while ((8 + hdr.size()) % 16) hdr += ' ';  // data section 16-byte aligned
    cache_bytes = 8 + hdr.size() + off;
    mkdir(root.c_str(), 0755);
    if (!ConvCache::make_room(root, cache_key, cache_bytes, &why)) { cache_note = "cache not written: " + why; return false; }
    cache_dir = root + "/" + cache_key;
    ConvCache::rm_rf(cache_dir);
    if (mkdir(cache_dir.c_str(), 0755) != 0) { cache_note = "cache not written: mkdir " + cache_dir + ": " + strerror(errno); return false; }
    const std::string f = cache_dir + "/model.safetensors";
    cache_fd = open(f.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    const uint64_t hl = hdr.size();
    if (cache_fd < 0 || pwrite(cache_fd, &hl, 8, 0) != 8 || pwrite(cache_fd, hdr.data(), hdr.size(), 8) != (ssize_t)hdr.size() ||
        ftruncate(cache_fd, (off_t)cache_bytes) != 0) {
      cache_note = "cache not written: " + f + ": " + strerror(errno);
      if (cache_fd >= 0) close(cache_fd);
      cache_fd = -1;
      ConvCache::rm_rf(cache_dir);
      return false;
    }
    size_t o = 8 + hdr.size();
    for (auto& [k, ti] : plan) { cache_off[k] = o; o += ti->nbytes; }
    return true;
  }
  void cache_put(const TensorInfo& ti, const void* dst) const {
    std::string name;
    for (auto& [k, v] : t)  // the index entry this TensorInfo is (by fd / offset / size)
      if (v.fd == ti.fd && v.off == ti.off && v.nbytes == ti.nbytes && v.dtype == ti.dtype && v.shape == ti.shape) { name = k; break; }
    auto it = cache_off.find(name);
    if (name.empty() || it == cache_off.end()) return;
    for (size_t done = 0; done < ti.nbytes;) {
      ssize_t w = pwrite(cache_fd, (const char*)dst + done, std::min<size_t>(ti.nbytes - done, 1 << 28), (off_t)(it->second + done));
      if (w < 0 && errno == EINTR) continue;
      if (w <= 0) {
        fprintf(stderr, "load cache: write failed (%s): cache abandoned\n", strerror(errno));
        close(cache_fd);
        cache_fd = -1;
        ConvCache::rm_rf(cache_dir);
        return;
      }
      done += (size_t)w;
    }
    std::lock_guard<std::mutex> l(mu);
    cache_written.insert(name);
  }
  // After the model is loaded: flush, write config.json and the manifest (last), drop the file's cached pages.
  void cache_finish() const {
    if (cache_fd < 0) return;
    int fd = cache_fd;
    cache_fd = -1;
    fcntl(fd, F_FULLFSYNC);
    if (void* p = mmap(nullptr, cache_bytes, PROT_READ, MAP_SHARED, fd, 0); p != MAP_FAILED) {
      msync(p, cache_bytes, MS_INVALIDATE);
      munmap(p, cache_bytes);
    }
    close(fd);
    std::string c;
    json_dump(cfg, c);
    std::string m = "{\"key\":\"" + cache_key + "\",\"source\":\"" + inner->dir + "\",\"source_id\":\"" + inner->id() +
                    "\",\"converter\":" + std::to_string(ConvCache::kVersion) + ",\"kind\":\"" + kind() + "\",\"unwritten\":[";
    bool first = true;
    for (auto& [k, o] : cache_off)
      if (!cache_written.count(k)) { m += (first ? "\"" : ",\"") + k + "\""; first = false; }
    m += "]}";
    auto put = [&](const std::string& f, const std::string& s2) {
      FILE* fp = fopen((cache_dir + "/" + f).c_str(), "w");
      if (!fp) return false;
      const bool ok = fwrite(s2.data(), 1, s2.size(), fp) == s2.size();
      return fclose(fp) == 0 && ok;
    };
    if (!put("config.json", c) || !put("inferd.json", m)) {
      fprintf(stderr, "load cache: could not write %s: removed\n", cache_dir.c_str());
      ConvCache::rm_rf(cache_dir);
      return;
    }
    cache_note = "cache written: " + cache_dir + " (" + std::to_string(cache_bytes >> 20) + " MiB)";
  }
  std::string id() const override { return inner->id(); }
  std::string kind() const override {
    return inner->kind() + (names.identity() ? "" : "+" + names.name) + (bits ? "+affine" + std::to_string(bits) + "g" + std::to_string(gs) : "");
  }
  // One line for the start-up table (what was converted, how long it took).
  std::string summary() const {
    char b[512];
    snprintf(b, sizeof b,
             "load: %s (%s): %zu tensors renamed (%s), %zu norms +1 (sanitize %s), %zu linears -> MLX affine %d-bit g%d (LOSSY: "
             "LOAD_QUANT): %d converted, %.2f GiB bf16 -> %.2f GiB in %.1f s",
             dir.c_str(), inner->kind().c_str(), n_renamed, names.name.c_str(), n_plus1, sz.name.c_str(), n_quant, bits, gs, conv_n,
             conv_in / 1073741824.0, conv_out / 1073741824.0, conv_s);
    std::string r = b;
    if (pf_workers > 0 && bits) {
      char p[160];
      snprintf(p, sizeof p, " (%zu prefetch workers, conversions done %.1f s after the load began; busy time summed over workers)",
               (size_t)pf_workers, pf_wall);
      r += p;
    }
    return cache_note.empty() ? r : r + "; " + cache_note;
  }
};

}  // namespace formats

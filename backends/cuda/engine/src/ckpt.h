// The 27B loader's checkpoint (sparkload lane, 29 Nov 2026): the engine's own single-file layout, mmapped exactly as
// before (SafeTensors), or anything fmt::VCkpt converts at load into that layout, tensor by tensor:
//   - an HF directory of sharded safetensors: Qwen/Qwen3.8-27B-FP8 (block FP8), Qwen/Qwen3.8-27B (bf16)
//   - a .gguf file (llama.cpp qwen35: Q8_0, K-quants, IQ4_XS / IQ4_NL / IQ3_S, F16 / BF16 / F32)
// Linears become per-channel FP8 by tools/conv_fp8pc.py's rule (byte-identical to its output for block FP8).
#pragma once
#include <map>
#include <memory>
#include <string>

#include "formats/vckpt.h"
#include "safetensors.h"

class Checkpoint {
 public:
  // Load-time conversion is a preview, opt-in only (CONVERT=1; run.sh sets it with WEIGHTS=): without it this is the
  // old path exactly, one mmapped model.safetensors and no header scan.
  static bool convert_on() { const char* c = getenv("CONVERT"); return c && *c && atoi(c) != 0; }
  void open(const std::string& path) {
    if (!convert_on()) {
      if (path.size() > 5 && path.compare(path.size() - 5, 5, ".gguf") == 0)
        DIE("%s: a GGUF loads only with CONVERT=1 (load-time conversion, preview; run.sh: WEIGHTS=<file>)", path.c_str());
      st_.open(path + "/model.safetensors");
      return;
    }
    if (!fmt::VCkpt::wants(path)) {
      st_.open(path + "/model.safetensors");
      return;
    }
    v_.reset(new fmt::VCkpt);
    v_->open(path);
    fprintf(stderr, "load-time conversion: %s\n", v_->describe().c_str());
  }
  // multi-shard models (Q36): the native shards one by one, or a source converted at load
  void open_file(const std::string& f) { st_.open(f); }
  void open_virtual(const std::string& path) {
    v_.reset(new fmt::VCkpt);
    v_->open(path);
    fprintf(stderr, "load-time conversion: %s\n", v_->describe().c_str());
  }
  void release(const STensor& s) const { if (!v_) st_.release(s); }
  bool virt() const { return (bool)v_; }
  bool has(const std::string& k) const { return v_ ? v_->has(k) : st_.has(k); }
  // The returned tensor's data stays valid until a get() of another conversion unit evicts it (fmt::VCkpt keeps
  // CONV_CACHE_MB, default 4096, of converted buffers): upload before fetching much else.
  const STensor& get(const std::string& k) {
    if (!v_) return st_.get(k);
    const fmt::VT& v = v_->get(k);
    STensor& s = cache_[k];
    s.dtype = v.dtype;
    s.shape = v.shape;
    s.data = v.data;
    s.bytes = v.bytes;
    return s;
  }
  void done() { if (v_) v_->release_all(); }  // after the upload: drop the source's page cache and the buffers
  bool kv_scales_default() const { return v_ && v_->kv_scales_default(); }
  std::string stats() const {
    if (!v_) return "";
    double s, gb;
    v_->stats(s, gb);
    char b[128];
    snprintf(b, sizeof b, " (converted %.1f GB of FP8 in %.1f s)", gb, s);
    return b;
  }

 private:
  SafeTensors st_;
  std::unique_ptr<fmt::VCkpt> v_;
  std::map<std::string, STensor> cache_;
};

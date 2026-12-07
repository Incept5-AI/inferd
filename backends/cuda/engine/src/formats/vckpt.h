// Virtual checkpoints (sparkload lane, 29 Nov 2026): a checkpoint that is not in the engine's own layout, presented
// tensor by tensor in that layout (unsloth/Qwen3.8-27B-NVFP4's names, FP8 per-channel linears), converted on demand at
// load. Host-only (plain C++, built with g++ -ffp-contract=off: the GGUF dequantisers and the FP8 rule must round
// exactly as their references).
//
// Sources:
//   hf      a directory of (sharded) safetensors with HF names: Qwen/Qwen3.8-27B-FP8 (block FP8, 128x128
//           weight_scale_inv), Qwen/Qwen3.8-27B (bf16), or any mix; per-channel FP8 tensors pass through
//   gguf    a llama.cpp `qwen35` GGUF (Qwen3.8-27B): every linear dequantised (any supported ggml type) then FP8
//           per-channel; norms / GDN vectors back to HF's convention in bf16 (V-head order and A_log undone)
// Linears the engine reads as FP8 (q/k/v/o, in_proj_qkv / in_proj_z / out_proj, gate / up / down, lm_head) come out
// as `.weight` F8_E4M3 [N, K] + `.weight_scale` BF16 [N, 1] by conv_fp8pc.py's rule (numerics.h); everything else as
// the engine's dtype (bf16). k_scale / v_scale (KV8 only) come from KV_SCALES=<safetensors with them> when set, else
// 1.0 with kv_scales_default set (the model refuses KV8=1 then unless KV8_UNCALIBRATED=1).
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fmt {

struct VT {
  std::string dtype;
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;  // valid until the next get() of a different conversion unit (LRU; see vckpt.cpp)
  size_t bytes = 0;
};

class VCkpt {
 public:
  VCkpt();
  ~VCkpt();
  // true when `path` is not a single-file checkpoint in the engine's own layout (so this class should open it)
  static bool wants(const std::string& path);
  void open(const std::string& path);
  bool has(const std::string& name) const;
  const VT& get(const std::string& name);  // dtype / shape always; data materialised on demand
  const VT& info(const std::string& name) const;  // dtype / shape only (no conversion)
  std::vector<std::string> names() const;   // every tensor, in load order
  std::string kind() const;                 // "hf" | "gguf"
  std::string describe() const;             // one start-up line: source, counts, conversions
  bool kv_scales_default() const;
  void release(const std::string& name);
  void release_all();  // every source page and converted buffer (after the load)  // drop the page cache behind a raw tensor (after its upload)
  void stats(double& conv_s, double& conv_gb) const;  // time spent converting, GB of FP8 produced
  struct Impl;

 private:
  std::unique_ptr<Impl> p;
};

}  // namespace fmt

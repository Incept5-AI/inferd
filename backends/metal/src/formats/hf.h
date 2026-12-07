// Value transforms that come with a Hugging Face source spelling (refactor P17/P28, loaders lane 28 Nov): what
// mlx_lm / mlx_vlm `sanitize` does to an HF checkpoint before serving or quantising it, so a native HF load holds the
// values an MLX conversion of the same files holds. Paired with the NameMap of the same family (names.h): a loader
// that maps HF names must apply these, never one without the other.
// Qwen3.5 / 3.6 / 3.8 (mlx_lm models/qwen3_5.py, applied when conv1d weights are still [C, 1, k]):
//   - conv1d.weight [C, 1, k] -> [C, k, 1] (moveaxis(2, 1)): the same bytes, only the shape changes;
//   - the zero-centred RMSNorm weights (input_layernorm, post_attention_layernorm, model.norm, q_norm, k_norm; NOT
//     linear_attn.norm) get + 1.0 in bf16 (one round to nearest even of float(w) + 1);
//   - mtp.* is dropped by mlx_lm (our MTP loaders read it themselves: its norms follow the same rule).
// Host-only: plain C++.
#pragma once
#include <string>
#include <vector>
#include "affine.h"

namespace formats {

struct Sanitize {
  std::string name = "none";
  std::vector<std::string> plus_one;  // canonical-name suffixes whose bf16 values get + 1
  bool conv_moveaxis = false;
  std::vector<std::string> keep_bf16;  // canonical-name suffixes never quantised at load (mlx_lm's predicate)
  bool keeps_bf16(const std::string& canonical) const {
    for (auto& s : keep_bf16)
      if (canonical.size() >= s.size() && canonical.compare(canonical.size() - s.size(), s.size(), s) == 0) return true;
    return false;
  }
  bool adds_one(const std::string& canonical) const {
    for (auto& s : plus_one)
      if (canonical.size() >= s.size() && canonical.compare(canonical.size() - s.size(), s.size(), s) == 0) return true;
    return false;
  }
  static Sanitize none() { return {}; }
  static Sanitize hf_qwen35() {
    Sanitize z;
    z.name = "hf-qwen3.5";
    z.plus_one = {".input_layernorm.weight", ".post_attention_layernorm.weight", "model.norm.weight", ".q_norm.weight",
                  ".k_norm.weight"};
    z.conv_moveaxis = true;
    return z;
  }
  // Qwen4-35B-A3B (mlx_lm models/qwen4_exp checkpoint.py `_FOLD_ONE`, model.py `quant_predicate`): the norms stored as
  // w for a 1 + w scale (NOT linear_attn.norm), conv1d [C, 1, k] -> [C, k, 1], and the MoE router (mlp.gate) never
  // quantised. The rest of sanitize (renames, experts, inject, n-gram re-split, FP8 decode) is Qwen4HfSource's.
  static Sanitize hf_qwen4() {
    Sanitize z;
    z.name = "hf-qwen4";
    z.plus_one = {"q_layernorm.weight", "k_layernorm.weight", "q_norm.weight", "k_norm.weight",
                  "hc_norm.weight", "norm_key.weight", "norm_query.weight", "norm_conv.weight"};
    z.conv_moveaxis = true;
    z.keep_bf16 = {".mlp.gate.weight"};
    return z;
  }
};

// + 1.0 on bf16 values in place, as MLX's bf16 add (float sum, round to nearest even).
inline void bf16_plus_one(uint16_t* v, size_t n) {
  for (size_t i = 0; i < n; i++) v[i] = f_bf16(bf16_f(v[i]) + 1.0f);
}

}  // namespace formats

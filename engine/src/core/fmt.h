// Weight storage formats as data (I1 / P17-P28 format kinds, 22 Nov 2026): what a quantized linear's bytes are, so
// load-time plans, byte budgets and kernel choice can be written once. Plain C++, no Metal. First users: Inkling 2 Mini's
// experts (NVFP4 and MXFP8, read in place from the checkpoint: modelopt NVFP4 is MLX's nvfp4 layout with the global
// scale amax / (448 * 6)); DeepSeek's FP8 block format is the next kind to add.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

namespace core {

enum class WFmt : uint8_t {
  BF16,    // plain bf16 rows
  Affine,  // MLX affine: uint bits per value, bf16 scale + bias per group
  NVFP4,   // E2M1 codes (low nibble first) x E4M3 scale per 16 values x one f32 global scale per matrix (amax / 2688)
  MXFP8,   // E4M3 codes x E8M0 scale (power of two) per 32 values
};

struct FmtSpec {
  WFmt kind = WFmt::BF16;
  int bits = 16, group = 0;          // bits per value; values per scale group (0: none)
  int scale_bytes = 0;               // bytes per group scale (affine: scale + bias)
  bool global_scale = false;         // one f32 per matrix (NVFP4)
  static FmtSpec bf16() { return {}; }
  static FmtSpec affine(int bits, int group) { return {WFmt::Affine, bits, group, 4, false}; }
  static FmtSpec nvfp4() { return {WFmt::NVFP4, 4, 16, 1, true}; }
  static FmtSpec mxfp8() { return {WFmt::MXFP8, 8, 32, 1, false}; }
  size_t row_bytes(int K) const { return (size_t)K * bits / 8; }                         // codes of one output row
  size_t row_scale_bytes(int K) const { return group ? (size_t)(K / group) * scale_bytes : 0; }
  size_t matrix_bytes(int N, int K) const { return (size_t)N * (row_bytes(K) + row_scale_bytes(K)) + (global_scale ? 4 : 0); }
  // Exact dequantization is representable in f32 for every kind (the `exact` class reads these, never requantizes).
  bool exact_in_f32() const { return true; }
  std::string name() const {
    switch (kind) {
      case WFmt::BF16: return "bf16";
      case WFmt::Affine: return "affine" + std::to_string(bits) + "g" + std::to_string(group);
      case WFmt::NVFP4: return "nvfp4";
      case WFmt::MXFP8: return "mxfp8";
    }
    return "?";
  }
};

}  // namespace core

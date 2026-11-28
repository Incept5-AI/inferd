// MLX-exact affine quantisation on the host (refactor P28, loaders lane 28 Nov; fixes PLAN known issue #17).
// The rule of MLX's Metal kernel `affine_quantize` (mlx/backend/metal/kernels/quantized.h, built with -fno-fast-math),
// which is what mlx_lm / mlx_vlm `convert` runs on Apple GPUs, so a bf16 checkpoint converted here gives the bytes an
// mlx-community 4-/8-bit conversion of the same weights has. Per group of `gs` values, in fp32:
//   w_min = min(w), w_max = max(0, max(w))             (the kernel seeds w_max with 0, w_min with the type's max)
//   scale = max((w_max - w_min) / (2^bits - 1), 1e-7)
//   side  = |w_min| > |w_max|; scale = side ? scale : -scale; edge = side ? w_min : w_max
//   q0 = round(edge / scale)                             (Metal round: half away from zero, as std::round)
//   q0 == 0: bias = 0 (scale kept); else scale = edge / q0, bias = edge
//   code  = min(round((w - bias) / scale), 2^bits - 1)   (from the fp32 scale and bias, not their bf16 roundings)
//   stored scale / bias = bf16(scale) / bf16(bias), round to nearest even
// Codes are packed as a little-endian bit stream per row (MLX's layout for every width: 2/4/8 in uint32 words, 3/6 in
// 3-byte packs, 5 in 5-byte packs). MLX's CPU fallback differs (w_max from the data, round half to even): not this.
// Host-only: plain C++.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

namespace formats {

inline float bf16_f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
inline uint16_t f_bf16(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);  // NaN stays a (quiet) NaN
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
inline float f16_f(uint16_t h) {  // IEEE half -> float (GGUF scales)
  const uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff;
  uint32_t u;
  if (e == 0) {
    if (!m) u = s;
    else { int k = -1; uint32_t mm = m; do { k++; mm <<= 1; } while (!(mm & 0x400)); u = s | ((uint32_t)(127 - 15 - k) << 23) | ((mm & 0x3ff) << 13); }
  } else if (e == 31) u = s | 0x7f800000u | (m << 13);
  else u = s | ((e + 127 - 15) << 23) | (m << 13);
  float f; memcpy(&f, &u, 4); return f;
}

// One row of K values (K % gs == 0) -> packed codes (K * bits / 8 bytes, zeroed by the caller or not: every bit is
// written), K / gs scales and biases. `w` is any element type convertible to float through `get(i)`.
template <class Get>
inline void affine_quantize_row(Get get, int K, int bits, int gs, uint8_t* codes, uint16_t* scales, uint16_t* biases) {
  const float n_bins = (float)((1 << bits) - 1), eps = 1e-7f;
  memset(codes, 0, (size_t)K * bits / 8);
  float v[128];
  for (int g0 = 0, gi = 0; g0 < K; g0 += gs, gi++) {
    float w_min = 3.38953139e38f /* bf16 max: Limits<bfloat16_t>::max */, w_max = 0.f;
    for (int i = 0; i < gs; i++) { v[i] = get(g0 + i); w_min = std::min(w_min, v[i]); w_max = std::max(w_max, v[i]); }
    float scale = std::max((w_max - w_min) / n_bins, eps);
    const bool side = std::fabs(w_min) > std::fabs(w_max);
    scale = side ? scale : -scale;
    const float edge = side ? w_min : w_max;
    const float q0 = std::round(edge / scale);
    const bool at_zero = q0 == 0.0f;
    scale = at_zero ? scale : edge / q0;
    const float bias = at_zero ? 0.f : edge;
    scales[gi] = f_bf16(scale);
    biases[gi] = f_bf16(bias);
    for (int i = 0; i < gs; i++) {
      float q = std::min(std::round((v[i] - bias) / scale), n_bins);
      if (!(q > 0.f)) q = 0.f;  // Metal's float -> uchar conversion saturates (and -0 / NaN give 0)
      const uint32_t c = (uint32_t)q;
      const size_t e = (size_t)(g0 + i);
      if (bits == 8) codes[e] = (uint8_t)c;                                  // the common widths: one store
      else if (bits == 4) codes[e >> 1] |= (uint8_t)(c << ((e & 1) * 4));    // low nibble first
      else {
        const size_t bit = e * bits;
        for (int b = 0; b < bits; b++)
          if ((c >> b) & 1u) codes[(bit + b) >> 3] |= (uint8_t)(1u << ((bit + b) & 7));
      }
    }
  }
}

inline bool affine_supported(int bits, int gs) {
  return bits >= 2 && bits <= 8 && bits != 7 && (gs == 32 || gs == 64 || gs == 128);
}

// A [rows, K] bf16 matrix -> MLX affine (codes [rows, K*bits/8], scales / biases [rows, K/gs]).
inline void affine_quantize_bf16(const uint16_t* w, int64_t rows, int K, int bits, int gs, uint8_t* codes, uint16_t* scales,
                                 uint16_t* biases) {
  const size_t rb = (size_t)K * bits / 8, G = (size_t)K / gs;
  for (int64_t r = 0; r < rows; r++) {
    const uint16_t* row = w + (size_t)r * K;
    affine_quantize_row([row](int i) { return bf16_f(row[i]); }, K, bits, gs, codes + r * rb, scales + r * G, biases + r * G);
  }
}

}  // namespace formats

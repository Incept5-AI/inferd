// NVIDIA ModelOpt NVFP4 (nvfp4-mac lane, 16 Dec 2026): the routed experts of nvidia/Qwen4-35B-A3B-NVFP4 (and RadixArk's
// checkpoint of the same layout), read natively. Per linear [N, K] the checkpoint stores
//   weight          U8 [N, K / 2]     two e2m1 codes a byte, even element in the low nibble
//   weight_scale    F8_E4M3 [N, K / 16]  one block scale per 16 values
//   weight_scale_2  F32 scalar        the tensor's second-level scale
//   input_scale     F32 scalar        the static activation scale of NVIDIA's W4A4 (not read: activations stay bf16)
// w = e2m1(code) x e4m3(scale) x weight_scale_2.
// The GPU kernels (kernels/moe/gguf_dec.h, type 100) read a row repacked from those bytes with no value changed:
//   16-byte header (fp32 weight_scale_2, 12 zero bytes), then K / 256 blocks of 144 B: the 128 code bytes of 256 values
//   as the file stores them, then their 16 scale bytes.
// Type 101 (NVFP4_ROWHDR=0, 17 Dec 2026): the same rows without the 16-byte header (K / 256 x 144 B; 0.47 GiB less on
// Qwen4-35B-A3B), the weight_scale_2 of every (expert, part) in a side table instead (table_bytes below). The kernels
// form every value with the same fp32 operations in the same order, so the results are byte-identical to type 100.
// Host-only: plain C++.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>

namespace formats::nvfp4 {

constexpr uint32_t kType = 100;  // inferd's native-stack type id for these rows (not a ggml type)
constexpr uint32_t kTypeSide = 101;  // the same rows without the header; weight_scale_2 in a side table
constexpr int kHeader = 16, kBlock = 256, kBlockBytes = 144;
inline size_t row_bytes(int64_t K, bool hdr = true) { return (hdr ? kHeader : 0) + (size_t)(K / kBlock) * kBlockBytes; }
// The side table of a type-101 stack [E][N] with nparts equal parts of Np = N / nparts rows each (gate | up: 2 x I;
// down: 1 x H): a 16-byte header {int32 Np, 0, 0, 0}, then fp32 s2[E * nparts], entry e * nparts + p = the
// weight_scale_2 of part p of expert e. Global row r = e * N + n reads entry r / Np (kernels/moe/gguf_dec.h nv_s2).
constexpr int kTabHeader = 16;
inline size_t table_bytes(int64_t E, int nparts) { return kTabHeader + (size_t)E * nparts * 4; }

// The format definitions, in fp64 (exact): e2m1 = sign x {0, 0.5, 1, 1.5, 2, 3, 4, 6}; e4m3fn = bias 7, subnormals at
// exponent 0, 0x7f / 0xff NaN, no infinities.
inline double e2m1(int c) {
  static const double m[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  return (c & 8) ? -m[c & 7] : m[c & 7];
}
inline double e4m3(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return NAN;
  const double v = e == 0 ? std::ldexp((double)m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
  return s ? -v : v;
}
inline bool e4m3_nan(uint8_t b) { return (b & 0x7f) == 0x7f; }

// One row: codes [K / 2] and scales [K / 16] as the checkpoint stores them, s2 = weight_scale_2 -> out[row_bytes(K)].
// hdr false: a type-101 row (no header; s2 goes to the side table).
inline void pack_row(const uint8_t* codes, const uint8_t* scales, float s2, int64_t K, uint8_t* out, bool hdr = true) {
  if (hdr) {
    memset(out, 0, kHeader);
    memcpy(out, &s2, 4);
  }
  for (int64_t b = 0; b < K / kBlock; b++) {
    uint8_t* o = out + (hdr ? kHeader : 0) + b * kBlockBytes;
    memcpy(o, codes + b * (kBlock / 2), kBlock / 2);
    memcpy(o + kBlock / 2, scales + b * (kBlock / 16), kBlock / 16);
  }
}

// Value j of a packed row, as the kernels form it: (2 x e2m1) x (fp32(e4m3 x s2) x 0.5), in fp32.
inline float packed_value(const uint8_t* row, int64_t j) {
  float s2;
  memcpy(&s2, row, 4);
  const uint8_t* b = row + kHeader + (j / kBlock) * kBlockBytes;
  const int o = (int)(j % kBlock);
  const int c = (b[o / 2] >> ((o & 1) * 4)) & 15;
  const float a = (float)e4m3(b[kBlock / 2 + o / 16]) * s2 * 0.5f;
  return (float)(2.0 * e2m1(c)) * a;
}

// The checkpoint's value at (row r, column j) in fp64 from the file's bytes (the reference for the tests).
inline double file_value(const uint8_t* codes, const uint8_t* scales, float s2, int64_t K, int64_t r, int64_t j) {
  const int c = (codes[r * (K / 2) + j / 2] >> ((j & 1) * 4)) & 15;
  return e2m1(c) * e4m3(scales[r * (K / 16) + j / 16]) * (double)s2;
}

}  // namespace formats::nvfp4

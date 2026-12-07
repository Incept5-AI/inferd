// Host numerics for load-time conversion (sparkload lane, 29 Nov 2026). Plain C++, no CUDA: the host tools build it
// with g++/clang on any box.
//
// The per-channel FP8 rule is tools/conv_fp8pc.py's, which the 27B production checkpoint (a DGX Spark, 15 Nov) was made
// with, reproduced value for value:
//   s_row = bf16_rne(amax_row / 448)        clamp_min(1e-12) first; amax over |W| of the row in fp32
//   q     = e4m3fn(clamp(W / s_row, -448, 448))   fp32 division by the *bf16-rounded* scale widened to fp32
// e4m3fn rounding is c10's fp8e4m3fn_from_fp32_value (round to nearest even, subnormals through a magic add), which is
// what torch's .to(torch.float8_e4m3fn) runs on the CPU and on CUDA.
// torch on CUDA divides by a CPU scalar as a multiply by its reciprocal (div_true_kernel_cuda), so amax / 448.0 there
// is amax * fp32(1/448); on the CPU it is a true division. conv_fp8pc ran with the GPU visible, so the default is the
// reciprocal (FP8PC_DIV=1 selects true division); fp8pc_check reports which one reproduces the reference file.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>

namespace fmt {

inline float bits_f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
inline uint32_t f_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
inline float bf16_f(uint16_t h) { return bits_f((uint32_t)h << 16); }
inline uint16_t f_bf16(float f) {  // round to nearest even (torch / c10 round_to_nearest_even)
  uint32_t u = f_bits(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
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
  return bits_f(u);
}
// e4m3fn byte -> float (exact)
inline float e4m3_f(uint8_t b) {
  const int s = b >> 7, e = (b >> 3) & 15, m = b & 7;
  float v;
  if (e == 15 && m == 7) v = NAN;
  else if (e == 0) v = std::ldexp((float)m, -9);
  else v = std::ldexp((float)(8 + m), e - 10);
  return s ? -v : v;
}
// float -> e4m3fn byte: c10::detail::fp8e4m3fn_from_fp32_value
inline uint8_t f_e4m3(float f) {
  const uint32_t fp8_max = UINT32_C(1087) << 20, denorm_mask = UINT32_C(141) << 23;
  uint32_t fb = f_bits(f);
  const uint32_t sign = fb & UINT32_C(0x80000000);
  fb ^= sign;
  uint8_t r;
  if (fb >= fp8_max) r = 0x7f;
  else if (fb < (UINT32_C(121) << 23)) {
    const float t = bits_f(fb) + bits_f(denorm_mask);  // one fp32 add (build with -ffp-contract=off)
    r = (uint8_t)(f_bits(t) - denorm_mask);
  } else {
    const uint32_t odd = (fb >> 20) & 1;
    fb += ((uint32_t)(7 - 127) << 23) + 0x7FFFF;
    fb += odd;
    r = (uint8_t)(fb >> 20);
  }
  return r | (uint8_t)(sign >> 24);
}

inline bool fp8pc_true_div() {
  static int v = [] { const char* e = getenv("FP8PC_DIV"); return e && *e ? atoi(e) : 0; }();
  return v != 0;
}

// One row of K fp32 values -> K e4m3 codes and the row's bf16 scale (conv_fp8pc's rule). Returns the scale as fp32.
inline float fp8pc_row(const float* w, int64_t K, uint8_t* q, uint16_t* s_out) {
  float amax = 0.f;
  for (int64_t i = 0; i < K; i++) { const float a = std::fabs(w[i]); amax = a > amax || std::isnan(a) ? a : amax; }
  const float sr = fp8pc_true_div() ? amax / 448.0f : amax * (float)(1.0 / 448.0);
  float s = sr;
  if (!(s >= 1e-12f)) s = s != s ? s : 1e-12f;  // clamp_min(1e-12) (NaN propagates)
  const uint16_t sb = f_bf16(s);
  const float sf = bf16_f(sb);
  for (int64_t i = 0; i < K; i++) {
    float y = w[i] / sf;
    y = y < -448.f ? -448.f : y > 448.f ? 448.f : y;
    q[i] = f_e4m3(y);
  }
  *s_out = sb;
  return sf;
}

}  // namespace fmt

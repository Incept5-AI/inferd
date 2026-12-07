// Activation quantization device helpers (fusable into norms / activations).
#pragma once
#include <cuda_fp4.h>

#include "common.h"

// Offset of SF byte for (row r, k-block kb) in the CUTLASS Sm1xx K-major layout; nkt = ceil(K/64).
__device__ __forceinline__ size_t sf_off(int r, int kb, int nkt) {
  return ((size_t)(r >> 7) * nkt + (kb >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (kb & 3);
}

// Quantize 16 floats (one NVFP4 block) -> 8 bytes + 1 fp8 scale byte. gin = input global scale.
__device__ __forceinline__ void quant_fp4_block(const float* v, float gin, uint8_t* out8, uint8_t* sf) {
  float amax = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) amax = fmaxf(amax, fabsf(v[i]));
  __nv_fp8_e4m3 s8(amax * (gin / 6.f));
  float s = float(s8);
  float inv = s > 0.f ? gin / s : 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float2 p = make_float2(v[2 * i] * inv, v[2 * i + 1] * inv);
    out8[i] = (uint8_t)__nv_cvt_float2_to_fp4x2(p, __NV_E2M1, cudaRoundNearest);
  }
  *sf = s8.__x;
}

// Offset of the SF byte for (row r, 32-wide K block kb) in the Sm1xx MX layout; nkt = ceil(K/128).
__device__ __forceinline__ size_t sf32_off(int r, int kb, int nkt) {
  return ((size_t)(r >> 7) * nkt + (kb >> 2)) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + (kb & 3);
}
// ue8m0 exponent byte for a 32-block with abs max amax: scale = 2^ceil(log2(amax/448)) so that |x/scale| <= 448.
__device__ __forceinline__ uint8_t mx_exp_byte(float amax) {
  float v = amax * (1.f / 448.f);
  if (!(v > 0.f)) return 0;
  uint32_t u = __float_as_uint(v);
  int e = (int)((u >> 23) & 0xff) - 127;
  if (u & 0x7fffff) e++;
  if ((u >> 23 & 0xff) == 0) e = -126;  // subnormal input: tiny block
  e = max(e, -127);
  return (uint8_t)(e + 127);
}
__device__ __forceinline__ float mx_inv_scale(uint8_t b) { return __uint_as_float((uint32_t)(254 - b) << 23); }  // 2^-(b-127)

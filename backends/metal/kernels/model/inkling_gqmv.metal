// Inkling 2 Mini (branch inkling, 22 Nov 2026): ink_gqmv, the routed experts' gather GEMV for NVFP4 (global scale) and
// MXFP8 (IDEAS #27, DeepSeek's ds_gqmv shape). Compiled with the same flags as kernels/linear/mlx_fpq.metal (MLX's
// defaults), because its outputs must equal MLX's fp_gather_qmv (fp_qmv_impl) bit for bit:
//   the same lane owns the same VPT values of every block (VPT = 8 for 4-bit, 4 for 8-bit; one 32-bit pack), the same
//   qdot expression (Dequantize<bits>, one scale multiply per block), the same per-lane order over blocks (a partial
//   last block only on the lanes MLX's remainder path covers), simd_sum, then x (global scale / 2688) for NVFP4.
// Unlike MLX, K is a compile-time constant and a lane's packs and scales for all its blocks and RPS rows are loaded
// before any arithmetic. Pair b = tid.z: x row lhs[b] (stride ldx), expert rhs[b], y row b (stride N).
// grid (1, N / (NSG * RPS), pairs), threads (32, NSG, 1); N % (NSG * RPS) == 0.
// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"
// clang-format on

template <int K, int BITS, int RPS, int NSG>
[[kernel]] void ink_gqmv(const device uint32_t* w [[buffer(0)]], const device uint8_t* scales [[buffer(1)]],
                         const device float* gscale [[buffer(2)]], const device bfloat16_t* x [[buffer(3)]],
                         const device uint32_t* lhs [[buffer(4)]], const device uint32_t* rhs [[buffer(5)]],
                         device bfloat16_t* y [[buffer(6)]], const constant int& N [[buffer(7)]],
                         const constant int& ldx [[buffer(8)]], uint3 tid [[threadgroup_position_in_grid]],
                         uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int GS = BITS == 4 ? 16 : 32;          // values per scale
  constexpr int VPT = 32 / BITS;                   // values per lane per block (one 32-bit pack)
  constexpr int BS = VPT * 32;                     // block
  constexpr int NB = (K + BS - 1) / BS;            // blocks (the last may be partial: K = 1152, 4-bit)
  constexpr int Kw = K * BITS / 8, Kg = K / GS;    // bytes and scales per row
  constexpr int SSP = GS / VPT;                    // lanes per scale
  typedef float U;
  const int b = tid.z, e = rhs[b];
  const int out_row = tid.y * (NSG * RPS) + simd_gid * RPS;
  const device uint8_t* ws = (const device uint8_t*)w + (size_t)e * N * Kw + (size_t)out_row * Kw + simd_lid * 4;
  const device uint8_t* sc = scales + (size_t)e * N * Kg + (size_t)out_row * Kg + simd_lid / SSP;
  x += (size_t)lhs[b] * ldx + simd_lid * VPT;
  y += (size_t)b * N + out_row;
  uint32_t wv[RPS][NB];
  uint8_t sv[RPS][NB];
#pragma unroll
  for (int r = 0; r < RPS; r++)
#pragma unroll
    for (int it = 0; it < NB; it++) {
      const bool act = it * BS + (int)simd_lid * VPT < K;
      wv[r][it] = act ? *(const device uint32_t*)(ws + (size_t)r * Kw + it * (BS * BITS / 8)) : 0u;
      sv[r][it] = act ? sc[r * Kg + it * (BS / GS)] : uint8_t(0);
    }
  U result[RPS] = {0};
#pragma unroll
  for (int it = 0; it < NB; it++) {
    if (it * BS + (int)simd_lid * VPT >= K) continue;  // MLX's remainder path: remaining <= 0 adds nothing
    thread U x_thread[VPT];
    load_vector<bfloat16_t, U, VPT>(x + it * BS, x_thread);
#pragma unroll
    for (int r = 0; r < RPS; r++) {
      const U s = dequantize_scale<U, GS>(sv[r][it]);
      U accum = 0;
      if constexpr (BITS == 4) {
        const uint16_t w0 = uint16_t(wv[r][it]), w1 = uint16_t(wv[r][it] >> 16);
        accum += (x_thread[0] * Dequantize<4>{}(w0) + x_thread[1] * Dequantize<4>{}(w0 >> 4) +
                  x_thread[2] * Dequantize<4>{}(w0 >> 8) + x_thread[3] * Dequantize<4>{}(w0 >> 12));
        accum += (x_thread[4] * Dequantize<4>{}(w1) + x_thread[5] * Dequantize<4>{}(w1 >> 4) +
                  x_thread[6] * Dequantize<4>{}(w1 >> 8) + x_thread[7] * Dequantize<4>{}(w1 >> 12));
      } else {
#pragma unroll
        for (int i = 0; i < 4; i++) accum += x_thread[i] * Dequantize<8>{}(uint8_t(wv[r][it] >> (8 * i)));
      }
      result[r] += s * accum;
    }
  }
  float inv_scale_enc = 1.0f;
  if constexpr (BITS == 4) inv_scale_enc = gscale[e] / (F8E4M3_MAX * F4E2M1_MAX);
#pragma unroll
  for (int r = 0; r < RPS; r++) {
    result[r] = simd_sum(result[r]);
    if (simd_lid == 0) {
      if constexpr (BITS == 4) y[r] = static_cast<bfloat16_t>(result[r] * inv_scale_enc);
      else y[r] = static_cast<bfloat16_t>(result[r]);
    }
  }
}
#define INK_GQMV(k, bits, rps, nsg)                                                                                   \
  template [[host_name("ink_gqmv_k" #k "_b" #bits "_r" #rps "_s" #nsg)]] [[kernel]] void ink_gqmv<k, bits, rps, nsg>( \
      const device uint32_t*, const device uint8_t*, const device float*, const device bfloat16_t*,                   \
      const device uint32_t*, const device uint32_t*, device bfloat16_t*, const constant int&, const constant int&,   \
      uint3, uint, uint);
#define INK_GQMV_K(k, bits) INK_GQMV(k, bits, 4, 2) INK_GQMV(k, bits, 2, 4) INK_GQMV(k, bits, 4, 4) INK_GQMV(k, bits, 8, 2) INK_GQMV(k, bits, 2, 2)
INK_GQMV_K(2304, 4) INK_GQMV_K(1152, 4) INK_GQMV_K(2304, 8) INK_GQMV_K(1152, 8)

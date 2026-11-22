// DeepSeek V4.1 (p20-ds): ds_gqmv, the routed experts' gather GEMV (DS_GQMV). A DeepSeek-only file compiled with the
// same flags as kernels/linear/mlx_fpq.metal (MLX's defaults), because its outputs must equal MLX's bit for bit.
// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"
// clang-format on

// ---- p20-ds: ds_gqmv, MLX's mxfp4 gather GEMV (fp_qmv_fast_impl for K % 512 == 0, PPT 2; fp_qmv_impl for the down
// projection, PPT 1) with every load of a lane issued before its arithmetic. K is a compile-time constant (5120 / 2304
// on DeepSeek V4.1), so a lane's NI = K / (256 PPT) weight packs and scales per row go to registers first. Per output
// row, the arithmetic is MLX's exactly: the same lane owns the same 8 PPT values of every block, the same qdot
// expression (Dequantize<4>, one scale multiply per block), the same per-lane order over blocks, and simd_sum. So the
// outputs are expected bit-equal to fp_gather_qmv[_fast] (tools/ds_gqmv_test checks). RPS rows a simdgroup and NSG
// simdgroups a threadgroup only regroup independent rows. Pair b = tid.z: x row lhs[b] (stride ldx), expert rhs[b],
// y row b. grid (1, N / (NSG * RPS), pairs), threads (32, NSG, 1). N % (NSG * RPS) == 0.
template <int K, int PPT, int RPS, int NSG>
[[kernel]] void ds_gqmv(const device uint32_t* w [[buffer(0)]], const device uint8_t* scales [[buffer(1)]],
                        const device bfloat16_t* x [[buffer(2)]], const device uint32_t* lhs [[buffer(3)]],
                        const device uint32_t* rhs [[buffer(4)]], device bfloat16_t* y [[buffer(5)]],
                        const constant int& N [[buffer(6)]], const constant int& ldx [[buffer(7)]],
                        uint3 tid [[threadgroup_position_in_grid]], uint simd_gid [[simdgroup_index_in_threadgroup]],
                        uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int VPT = 8 * PPT, BS = VPT * 32, NI = K / BS, SSP = 32 / VPT, Kw = K / 2, Kg = K / 32;
  static_assert(K % BS == 0, "K must be a multiple of the block");
  typedef float U;
  const int b = tid.z;
  const int out_row = tid.y * (NSG * RPS) + simd_gid * RPS;
  const device uint8_t* ws = (const device uint8_t*)w + (size_t)rhs[b] * N * Kw + (size_t)out_row * Kw + simd_lid * PPT * 4;
  const device uint8_t* sc = scales + (size_t)rhs[b] * N * Kg + (size_t)out_row * Kg + simd_lid / SSP;
  x += (size_t)lhs[b] * ldx + simd_lid * VPT;
  y += (size_t)b * N + out_row;
  uint wv[RPS][NI][PPT];
  uint8_t sv[RPS][NI];
#pragma unroll
  for (int r = 0; r < RPS; r++)
#pragma unroll
    for (int it = 0; it < NI; it++) {
      const device uint32_t* wp = (const device uint32_t*)(ws + (size_t)r * Kw + it * (BS / 2));
#pragma unroll
      for (int p = 0; p < PPT; p++) wv[r][it][p] = wp[p];
      sv[r][it] = sc[r * Kg + it * (BS / 32)];
    }
  U result[RPS] = {0};
#pragma unroll
  for (int it = 0; it < NI; it++) {
    thread U x_thread[VPT];
    load_vector<bfloat16_t, U, VPT>(x + it * BS, x_thread);
#pragma unroll
    for (int r = 0; r < RPS; r++) {
      const U s = dequantize_scale<U, 32>(sv[r][it]);
      U accum = 0;
#pragma unroll
      for (int i = 0; i < VPT / 4; i++) {
        const uint16_t wsi = uint16_t(wv[r][it][i / 2] >> (16 * (i % 2)));
        accum += (x_thread[4 * i] * Dequantize<4>{}(wsi) + x_thread[4 * i + 1] * Dequantize<4>{}(wsi >> 4) +
                  x_thread[4 * i + 2] * Dequantize<4>{}(wsi >> 8) + x_thread[4 * i + 3] * Dequantize<4>{}(wsi >> 12));
      }
      result[r] += s * accum;
    }
  }
#pragma unroll
  for (int r = 0; r < RPS; r++) {
    result[r] = simd_sum(result[r]);
    if (simd_lid == 0) y[r] = static_cast<bfloat16_t>(result[r]);
  }
}
#define DS_GQMV(k, ppt, rps, nsg)                                                                                          \
  template [[host_name("ds_gqmv_k" #k "_r" #rps "_s" #nsg)]] [[kernel]] void ds_gqmv<k, ppt, rps, nsg>(                     \
      const device uint32_t*, const device uint8_t*, const device bfloat16_t*, const device uint32_t*,                    \
      const device uint32_t*, device bfloat16_t*, const constant int&, const constant int&, uint3, uint, uint);
#define DS_GQMV_K(k, ppt) DS_GQMV(k, ppt, 4, 2) DS_GQMV(k, ppt, 2, 4) DS_GQMV(k, ppt, 4, 4) DS_GQMV(k, ppt, 8, 2) DS_GQMV(k, ppt, 2, 2)
DS_GQMV_K(5120, 2)
DS_GQMV_K(2304, 1)

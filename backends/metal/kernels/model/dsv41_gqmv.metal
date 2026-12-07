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

// ---- p20-ds (22 Nov, afternoon): ds_xl, MLX's mxfp4 gather GEMV with only the memory layout and threadgroup shape
// free. The bodies below are fp_qmv_fast_impl (FAST: K % 512 == 0, gate/up) and fp_qmv_impl's N >= 8 branch (down, K
// 2304: the last block through qdot_safe with the runtime `remaining`, as MLX) copied statement for statement; the only
// edits are (a) NSG simdgroups a threadgroup instead of 2 (rows are independent), (b) the row and block steps of the
// weight and scale pointers. WT / ST: weights / scales tile-major per simdgroup (4 rows): for row 4t + r and k-block b,
// the 4 rows' chunks of block b are adjacent (w byte (4t) * K/2 + b * 4 * BS/2 + r * BS/2 + j; scale (4t) * K/32 +
// b * 4 * BS/32 + r * BS/32 + j). The first row of a tile starts where MLX's does, so only the two steps change.
// A lane owns the same values, in the same order, through the same qdot / qdot_safe / dequantize_scale / simd_sum.
// MLX's qdot (bits 4), reading the packed weights from registers instead of device memory (PF variants).
template <typename U, int values_per_thread>
inline U ds_qdot_t(const thread uint8_t* w, const thread U* x_thread, U scale) {
  U accum = 0;
  const thread uint16_t* ws = (const thread uint16_t*)w;
  for (int i = 0; i < (values_per_thread / 4); i++) {
    accum +=
        (x_thread[4 * i] * Dequantize<4>{}(ws[i]) +
         x_thread[4 * i + 1] * Dequantize<4>{}(ws[i] >> 4) +
         x_thread[4 * i + 2] * Dequantize<4>{}(ws[i] >> 8) +
         x_thread[4 * i + 3] * Dequantize<4>{}(ws[i] >> 12));
  }
  return scale * accum;
}

template <int NSG, bool WT, bool ST, bool PF>
METAL_FUNC void ds_xl_fast_impl(const device uint32_t* w, const device uint8_t* scales, const device bfloat16_t* x,
                                device bfloat16_t* y, const constant int& in_vec_size, const constant int& out_vec_size,
                                uint3 tid, uint simd_gid, uint simd_lid) {
  constexpr int packs_per_thread = 2;
  constexpr int num_simdgroups = NSG;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<32, 4>();
  constexpr int bytes_per_pack = get_bytes_per_pack<32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = 32 / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;
  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / 32;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) + simd_gid * results_per_simdgroup;
  const int w_row = WT ? block_size * bytes_per_pack / pack_factor : in_vec_size_w;
  const int w_blk = WT ? results_per_simdgroup * block_size * bytes_per_pack / pack_factor : block_size * bytes_per_pack / pack_factor;
  const int s_row = ST ? block_size / 32 : in_vec_size_g;
  const int s_blk = ST ? results_per_simdgroup * block_size / 32 : block_size / 32;

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  if (PF) {  // the next block's weights and scales are loaded before this block's arithmetic
    uint2 wn[results_per_simdgroup];
    uint8_t sn[results_per_simdgroup];
    for (int row = 0; row < results_per_simdgroup; row++) {
      wn[row] = *(const device uint2*)(ws + row * w_row);
      sn[row] = scales[row * s_row];
    }
    for (int k = 0; k < in_vec_size; k += block_size) {
      uint2 wc[results_per_simdgroup];
      uint8_t sc[results_per_simdgroup];
      for (int row = 0; row < results_per_simdgroup; row++) wc[row] = wn[row], sc[row] = sn[row];
      if (k + block_size < in_vec_size)
        for (int row = 0; row < results_per_simdgroup; row++) {
          wn[row] = *(const device uint2*)(ws + w_blk + row * w_row);
          sn[row] = scales[s_blk + row * s_row];
        }
      load_vector<bfloat16_t, U, values_per_thread>(x, x_thread);

      for (int row = 0; row < results_per_simdgroup; row++) {
        U s = dequantize_scale<U, 32>(sc[row]);
        result[row] += ds_qdot_t<U, values_per_thread>((const thread uint8_t*)&wc[row], x_thread, s);
      }

      ws += w_blk;
      scales += s_blk;
      x += block_size;
    }
  } else
  for (int k = 0; k < in_vec_size; k += block_size) {
    load_vector<bfloat16_t, U, values_per_thread>(x, x_thread);

    for (int row = 0; row < results_per_simdgroup; row++) {
      auto wl = (const device uint8_t*)(ws + row * w_row);
      const device auto* sl = scales + row * s_row;

      U s = dequantize_scale<U, 32>(sl[0]);
      result[row] += qdot<U, values_per_thread, 4>(wl, x_thread, s);
    }

    ws += w_blk;
    scales += s_blk;
    x += block_size;
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[row] = static_cast<bfloat16_t>(result[row]);
    }
  }
}

template <int NSG, bool WT, bool ST, bool PF>
METAL_FUNC void ds_xl_impl(const device uint32_t* w, const device uint8_t* scales, const device bfloat16_t* x,
                           device bfloat16_t* y, const constant int& in_vec_size, const constant int& out_vec_size,
                           uint3 tid, uint simd_gid, uint simd_lid) {
  constexpr int num_simdgroups = NSG;
  constexpr int results_per_simdgroup = 4;
  constexpr int packs_per_thread = 1;
  constexpr int pack_factor = get_pack_factor<32, 4>();
  constexpr int bytes_per_pack = get_bytes_per_pack<32>();

  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = 32 / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / 32;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) + simd_gid * results_per_simdgroup;
  const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);
  const int w_row = WT ? block_size * bytes_per_pack / pack_factor : in_vec_size_w;
  const int w_blk = WT ? results_per_simdgroup * block_size * bytes_per_pack / pack_factor : block_size * bytes_per_pack / pack_factor;
  const int s_row = ST ? block_size / 32 : in_vec_size_g;
  const int s_blk = ST ? results_per_simdgroup * block_size / 32 : block_size / 32;

  if (out_row >= out_vec_size) {
    return;
  }

  // (MLX's out_vec_size < NSG * 4 branch is not taken: the host requires N % (NSG * 4) == 0)
  ws += used_out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += used_out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + used_out_row;

  int k = 0;
  if (PF) {  // main blocks: the next block's weights and scales loaded before this block's arithmetic (tail as MLX)
    uint wn[results_per_simdgroup];
    uint8_t sn[results_per_simdgroup];
    for (int row = 0; row < results_per_simdgroup; row++) {
      wn[row] = *(const device uint*)(ws + row * w_row);
      sn[row] = scales[row * s_row];
    }
    for (; k < in_vec_size - block_size; k += block_size) {
      uint wc[results_per_simdgroup];
      uint8_t sc[results_per_simdgroup];
      for (int row = 0; row < results_per_simdgroup; row++) wc[row] = wn[row], sc[row] = sn[row];
      if (k + block_size < in_vec_size - block_size)
        for (int row = 0; row < results_per_simdgroup; row++) {
          wn[row] = *(const device uint*)(ws + w_blk + row * w_row);
          sn[row] = scales[s_blk + row * s_row];
        }
      load_vector<bfloat16_t, U, values_per_thread>(x, x_thread);

      for (int row = 0; row < results_per_simdgroup; row++) {
        U s = dequantize_scale<U, 32>(sc[row]);
        result[row] += ds_qdot_t<U, values_per_thread>((const thread uint8_t*)&wc[row], x_thread, s);
      }

      ws += w_blk;
      scales += s_blk;
      x += block_size;
    }
  } else
  for (; k < in_vec_size - block_size; k += block_size) {
    load_vector<bfloat16_t, U, values_per_thread>(x, x_thread);

    for (int row = 0; row < results_per_simdgroup; row++) {
      auto wl = (const device uint8_t*)(ws + row * w_row);
      const device auto* sl = scales + row * s_row;

      U s = dequantize_scale<U, 32>(sl[0]);
      result[row] += qdot<U, values_per_thread, 4>(wl, x_thread, s);
    }

    ws += w_blk;
    scales += s_blk;
    x += block_size;
  }
  const int remaining = clamp(static_cast<int>(in_vec_size - k - simd_lid * values_per_thread), 0, values_per_thread);
  if (remaining > 0) {
    load_vector_safe<bfloat16_t, U, values_per_thread>(x, x_thread, remaining);

    for (int row = 0; row < results_per_simdgroup; row++) {
      auto wl = (const device uint8_t*)(ws + row * w_row);
      const device auto* sl = scales + row * s_row;

      U s = dequantize_scale<U, 32>(sl[0]);
      result[row] += qdot_safe<U, values_per_thread, 4>(wl, x_thread, s, remaining);
    }
  }
  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0) {
      y[row] = static_cast<bfloat16_t>(result[row]);
    }
  }
}

// Pair b = tid.z: x row lhs[b] (stride ldx), expert rhs[b], y row b (stride N). grid (1, N / (4 NSG), pairs), threads
// (32, NSG, 1). The expert offsets are MLX's adjust_matrix_offsets for one batch dim (64-bit products).
template <int NSG, bool WT, bool ST, bool FAST, bool PF>
[[kernel]] void ds_xl(const device uint32_t* w [[buffer(0)]], const device uint8_t* scales [[buffer(1)]],
                      const device bfloat16_t* x [[buffer(2)]], const device uint32_t* lhs [[buffer(3)]],
                      const device uint32_t* rhs [[buffer(4)]], device bfloat16_t* y [[buffer(5)]],
                      const constant int& K [[buffer(6)]], const constant int& N [[buffer(7)]],
                      const constant int64_t& ldx [[buffer(8)]], uint3 tid [[threadgroup_position_in_grid]],
                      uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint32_t x_idx = lhs[tid.z], w_idx = rhs[tid.z];
  x += x_idx * ldx;
  w += w_idx * (int64_t(N) * K / 8);
  scales += w_idx * (int64_t(N) * K / 32);
  y += tid.z * N;
  if (FAST) ds_xl_fast_impl<NSG, WT, ST, PF>(w, scales, x, y, K, N, tid, simd_gid, simd_lid);
  else ds_xl_impl<NSG, WT, ST, PF>(w, scales, x, y, K, N, tid, simd_gid, simd_lid);
}
#define DS_XL1(nsg, wt, st, f, pf)                                                                                         \
  template [[host_name("ds_xl_s" #nsg "_w" #wt "_s" #st "_f" #f "_p" #pf)]] [[kernel]] void ds_xl<nsg, wt, st, f, pf>(     \
      const device uint32_t*, const device uint8_t*, const device bfloat16_t*, const device uint32_t*,                    \
      const device uint32_t*, device bfloat16_t*, const constant int&, const constant int&, const constant int64_t&,      \
      uint3, uint, uint);
#define DS_XL2(nsg, f, pf) DS_XL1(nsg, 0, 0, f, pf) DS_XL1(nsg, 0, 1, f, pf) DS_XL1(nsg, 1, 0, f, pf) DS_XL1(nsg, 1, 1, f, pf)
#define DS_XL3(f, pf) DS_XL2(2, f, pf) DS_XL2(4, f, pf) DS_XL2(8, f, pf)
DS_XL3(0, 0)
DS_XL3(1, 0)
DS_XL3(0, 1)
DS_XL3(1, 1)

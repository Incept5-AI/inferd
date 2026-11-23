// Inkling 2 Mini: the head on the GPU's tensor units for steps of many decode rows (23 Nov 2026, opt-in INK_HEAD_NAX).
// C[M][N] (f32) = X[M][K] (bf16) x W[N][K]^T (bf16): MLX's NAX bf16 GEMM (third_party/mlx, steel_gemm_fused_nax.h `gemm`,
// MIT) with the non-transposed A / transposed B case only, no batch, no output source, and an f32 destination: the
// f32 accumulator tile is stored without rounding to bf16 (the logits need more than bf16's 8 mantissa bits). The loop
// (gemm_loop) and its K order are MLX's, unchanged; a row's result does not depend on M or on its tile.
// Function constants 200 / 201 / 202 = M / N / K are multiples of the block (as mlx_gemm_*).
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm_nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/kernels/steel_gemm_fused_nax.h"

template <typename T, int BM, int BN, int BK, int WM, int WN, typename AccumType = float>
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]] void ink_gemm_f32(
    const device T* A [[buffer(0)]], const device T* B [[buffer(1)]], device float* D [[buffer(3)]],
    const constant GEMMParams* params [[buffer(4)]], uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]]) {
  const int tid_y = ((tid.y) << params->swizzle_log) + ((tid.x) & ((1 << params->swizzle_log) - 1));
  const int tid_x = (tid.x) >> params->swizzle_log;
  if (params->tiles_n <= tid_x || params->tiles_m <= tid_y) return;
  threadgroup_barrier(mem_flags::mem_none);
  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;
  A += size_t(c_row) * params->lda;
  B += size_t(c_col) * params->ldb;
  D += size_t(c_row) * params->ldd + size_t(c_col);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;
  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  const short tm = SM * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);
  const int sgp_sm_int = align_M ? int(SM) : min(int(SM), params->M - (c_row + tm));
  const short sgp_sm = short(sgp_sm_int);
  const bool is_unaligned_sm = align_M ? false : (sgp_sm != SM);
  const int sgp_sn_int = align_N ? int(SN) : min(int(SN), params->N - (c_col + tn));
  const short sgp_sn = short(sgp_sn_int);
  const bool is_unaligned_sn = align_N ? false : (sgp_sn != SN);
  A += tm * params->lda;
  B += tn * params->ldb;
  D += tm * params->ldd + tn;

  NAXTile<AccumType, TM, TN> Dtile;
  dispatch_bool(align_K, [&](auto kAlignedK) {
    dispatch_bool(align_M || !is_unaligned_sm, [&](auto kAlignedM) {
      dispatch_bool(align_N || !is_unaligned_sn, [&](auto kAlignedN) {
        Dtile = gemm_loop<T, SM, SN, SK, BK, false, true, kAlignedM.value, kAlignedN.value, kAlignedK.value, AccumType>(
            A, B, params->lda, params->ldb, params->K, params->gemm_k_iterations_aligned, sgp_sm, sgp_sn);
        if ((kAlignedM.value || sgp_sm > 0) && (kAlignedN.value || sgp_sn > 0)) {
          if constexpr (kAlignedM && kAlignedN) {
            Dtile.store(D, int(params->ldd));
          } else {
            Dtile.store_safe(D, int(params->ldd), short2(sgp_sn, sgp_sm));
          }
        }
      });
    });
  });
}
instantiate_kernel("ink_head_nax_bm64_bn128_bk256", ink_gemm_f32, bfloat, 64, 128, 256, 2, 4, float)

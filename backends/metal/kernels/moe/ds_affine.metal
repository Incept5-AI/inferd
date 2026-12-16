// DeepSeek-V4.1 routed experts in MLX affine form (low-bit MLX checkpoints for 256 GB Macs: 2/3/4-bit experts, group
// 64 or 128; src/mxq.h MxExperts::affine). MLX's own kernels from the vendored third_party/mlx (MIT), bfloat only:
//   affine_gather_qmv[_fast]_bfloat16_t_gs_<gs>_b_<bits>   one GEMV per (row, expert) pair (decode)
//   ds_agqmm_b<bits>_g<gs>_bm<16|64>                       NAX gathered matmul over expert-sorted rows (prefill)
//   ds_agqmm_sg_b<bits>_g<gs>                              the no-NAX twin (M1-M4; src/ops/gather.h)
// This file: the GEMVs and the no-NAX matmul (quantized.h); ds_affine_nax.metal: the NAX matmul (quantized_nax.h; the
// two headers cannot share a file). Both are flip-aware through function constant 40: callers pass 40 = false (never flipped).
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/quantized.h"

#define DS_AGQMV(gs, bits) \
  instantiate_kernel("affine_gather_qmv_fast_bfloat16_t_gs_" #gs "_b_" #bits, affine_gather_qmv_fast, bfloat16_t, gs, bits) \
  instantiate_kernel("affine_gather_qmv_bfloat16_t_gs_" #gs "_b_" #bits, affine_gather_qmv, bfloat16_t, gs, bits)
#define DS_AGQMM(gs, bits) \
  instantiate_kernel("ds_agqmm_sg_b" #bits "_g" #gs, affine_gather_qmm_rhs, bfloat16_t, gs, bits, 16, 32, 32, 1, 2, true)
#define DS_AFFINE(gs, bits) DS_AGQMV(gs, bits) DS_AGQMM(gs, bits)

DS_AFFINE(64, 2) DS_AFFINE(64, 3) DS_AFFINE(64, 4) DS_AFFINE(64, 8)
DS_AFFINE(128, 2) DS_AFFINE(128, 3) DS_AFFINE(128, 4) DS_AFFINE(128, 8)

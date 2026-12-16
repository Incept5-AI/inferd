// DeepSeek-V4.1 affine routed experts, prefill on NAX GPUs: MLX's affine_gather_qmm_rhs_nax over expert-sorted rows
// (vendored third_party/mlx, MIT), bfloat. Name: ds_agqmm_b<bits>_g<gs>_bm<16|64>. See ds_affine.metal.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/loader.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"

#define DS_AGQMM(gs, bits) \
  instantiate_kernel("ds_agqmm_b" #bits "_g" #gs "_bm16", affine_gather_qmm_rhs_nax, bfloat16_t, gs, bits, 16, 64, 64, 1, 2, true) \
  instantiate_kernel("ds_agqmm_b" #bits "_g" #gs "_bm64", affine_gather_qmm_rhs_nax, bfloat16_t, gs, bits, 64, 64, 64, 2, 2, true)

DS_AGQMM(64, 2) DS_AGQMM(64, 3) DS_AGQMM(64, 4) DS_AGQMM(64, 8)
DS_AGQMM(128, 2) DS_AGQMM(128, 3) DS_AGQMM(128, 4) DS_AGQMM(128, 8)

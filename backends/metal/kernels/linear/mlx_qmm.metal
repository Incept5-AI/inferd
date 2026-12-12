// MLX's NAX quantized matmul (vendored from third_party/mlx; see its README for our patches), instantiated for this engine:
// affine, group 64, bfloat, transposed weights, unbatched. Name: mlx_qmm_b<bits>_bm<BM>_al<aligned N>.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/loader.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"

#define QMM(bits, bm, al) \
  instantiate_kernel("mlx_qmm_b" #bits "_bm" #bm "_al" #al, affine_qmm_t_nax, bfloat16_t, 64, bits, al, false, bm, 64, 64, 2, 2)
QMM(4, 32, true) QMM(4, 32, false) QMM(4, 64, true) QMM(4, 64, false)
QMM(8, 32, true) QMM(8, 32, false) QMM(8, 64, true) QMM(8, 64, false)
QMM(5, 32, true) QMM(5, 32, false) QMM(5, 64, true) QMM(5, 64, false)
QMM(6, 32, true) QMM(6, 32, false) QMM(6, 64, true) QMM(6, 64, false)
// 16-row tiles (QMM_BM16, q27-single 2026-11-21): 2 simdgroups (WM 1 x WN 2), each the same 16 x 32 sub-tile as in the
// 32-row tile, so rows 0..15 get the same instructions and bits; the 32-row tile at M <= 16 spent half its MMAs on padding.
#define QMM16(bits, al) \
  instantiate_kernel("mlx_qmm_b" #bits "_bm16_al" #al, affine_qmm_t_nax, bfloat16_t, 64, bits, al, false, 16, 64, 64, 1, 2)
QMM16(4, true) QMM16(4, false) QMM16(8, true) QMM16(8, false) QMM16(5, true) QMM16(5, false) QMM16(6, true) QMM16(6, false)
// 128-row tiles for prefill-sized steps (QMM_BM128, gap-prefill 12 Dec): "_w4" = 8 simdgroups (WM 4 x WN 2), each the
// same 32 x 32 sub-tile as in the 64-row tile (same fragments, same K order: same bits), one dequantized weight tile per
// 128 rows instead of 64; "_w2" = 4 simdgroups (WM 2 x WN 2) of 64 x 32 each (TM 4: the same per-fragment K order).
#define QMM128(bits, al) \
  instantiate_kernel("mlx_qmm_b" #bits "_bm128_w4_al" #al, affine_qmm_t_nax, bfloat16_t, 64, bits, al, false, 128, 64, 64, 4, 2) \
  instantiate_kernel("mlx_qmm_b" #bits "_bm128_w2_al" #al, affine_qmm_t_nax, bfloat16_t, 64, bits, al, false, 128, 64, 64, 2, 2)
QMM128(4, true) QMM128(4, false) QMM128(8, true) QMM128(8, false)

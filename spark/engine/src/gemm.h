#pragma once
#include "common.h"

// NVFP4 weight: q packed [N, K/2] (low nibble = even k), sf in CUTLASS swizzled layout, dequant = q*sf*alpha_w.
struct Fp4W {
  uint8_t* q = nullptr;
  uint8_t* sf = nullptr;
  int N = 0, K = 0;
  float alpha_w = 1.f;  // 1 / weight_global_scale
  float gin = 1.f;      // input_global_scale (activation quant multiplier)
  uint8_t* sfr = nullptr;  // the same scales row-major [N][K/16] for the skinny GEMV (gemv_prepare_fp4), or null
};
// NVFP4 activation: q [Mpad, K/2], sf swizzled for Mpad rows; value = q*sf/gin.
struct Fp4Act {
  uint8_t* q = nullptr;
  uint8_t* sf = nullptr;
  float gin = 1.f;
};
// FP8 weight (per output channel scale), activation (per token scale).
struct Fp8W {
  fp8* q = nullptr;
  float* scale = nullptr;
  int N = 0, K = 0;
};
struct Fp8Act {
  fp8* q = nullptr;
  float* scale = nullptr;
};

// MXFP8 (OCP microscaling): e4m3 values, one ue8m0 scale per 32 along K, sf in the Sm1xx atom layout (vec 32).
struct Mx8W {
  fp8* q = nullptr;
  uint8_t* sf = nullptr;
  int N = 0, K = 0;
};
struct Mx8Act {
  fp8* q = nullptr;
  uint8_t* sf = nullptr;  // swizzled for the padded row count
};

void gemm_init(size_t ws_bytes);
// INK_CHECK_LAUNCH=1 (any model; ink_check sets it): DIE on a pending kernel-launch error, naming `where`. Checked at the
// entry of every GEMM here. Needed because cudaFuncSetAttribute, which CUTLASS calls inside every GEMM, silently CLEARS a
// pending launch error (2026-11-30: a k_swiglu launch with grid.y > 65,535 vanished that way).
void launch_check(const char* where);
void gemm_mx8(const Mx8Act& a, const Mx8W& w, bf16* D, int M, cudaStream_t st);  // D = A W^T (bf16)
size_t sf32_offset_host(int r, int kb, int K);  // kb = index of the 32-wide K block
size_t sf32_bytes(int rows, int K);
size_t sf32_offset_cute(int r, int kb, int M, int N, int K, bool isA);
// Grouped NVFP4 GEMM over E experts (all experts' weights contiguous, w_stride / sfw_stride bytes apart).
// Group e: rows [offs[e], offs[e]+cnt[e]) of A (fp4 [rows][K/2]), its scale factors at SFA + sfoff[e] (atom layout for
// cnt[e] rows), D rows at the same offsets, alpha[e] the dequant product. Groups with cnt 0 are skipped.
struct MoeGemmArgs {
  int E = 0, N = 0, K = 0;
  const int *cnt = nullptr, *offs = nullptr;
  const long long* sfoff = nullptr;
  const uint8_t *A = nullptr, *SFA = nullptr, *W = nullptr, *SFW = nullptr;
  size_t w_stride = 0, sfw_stride = 0;
  const float* alpha = nullptr;
  bf16* D = nullptr;
};
void gemm_fp4_grouped(const MoeGemmArgs& a, cudaStream_t st);
void gemm_fp4(const Fp4Act& a, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st);
void gemm_fp8(const Fp8Act& a, const Fp8W& w, bf16* D, const bf16* C, int M, cudaStream_t st);
void gemm_bf16(const bf16* A, const bf16* W, bf16* D, int M, int N, int K, cudaStream_t st);  // D = A W^T
void gemm_bf16_f32(const bf16* A, const bf16* W, float* D, int M, int N, int K, cudaStream_t st);  // fp32 D
size_t sf_offset_host(int r, int kb, int K);
size_t sf_bytes(int rows, int K);
size_t sf_offset_cute(int r, int kb, int M, int N, int K, bool isA);

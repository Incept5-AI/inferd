#pragma once
#include "common.h"
// y[M][N] = x[M][K] W[N][K]^T for M <= 64 (bf16, fp32 accumulate, split-K); K % 64 == 0.
void gemm_bf16_skinny(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, cudaStream_t st);
// HC8: fp8 e4m3 weights W[N][K] with a fp32 scale per row (ws[N]); M <= 128, K % 64 == 0
void gemm_fp8w_skinny(const bf16* x, const uint8_t* W, const float* ws, bf16* y, int M, int N, int K, cudaStream_t st);
// bumped whenever the split-K scratch is reallocated (CUDA graphs that captured the old buffer must be dropped)
int skinny_scratch_gen();

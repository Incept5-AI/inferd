#pragma once
#include <cstdlib>
#include "gemm.h"
// Skinny-M GEMV (src/gemv.cu): the decode / verify path for M <= GEMV_MAX rows, same math as gemm_fp4 / gemm_fp8.
constexpr int GEMV_MAX = 8;
void gemv_init(size_t ws_bytes);
void gemv_prepare_fp4(Fp4W& w);  // row-major scale copy (w.sfr) at load: required before gemv_fp4
bool gemv_ok(int M, int K, bool fp4);  // M in 1..GEMV_MAX and K a multiple of the chunk (1024 fp4, 512 fp8)
void gemv_fp4(const Fp4Act& a, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st);
void gemv_fp8(const Fp8Act& a, const Fp8W& w, bf16* D, const bf16* C, int M, cudaStream_t st);
// exact preset: bf16 activations. gemv_*_x for M <= GEMV_MAX; exact_* for any M (exact bf16 weight slices + bf16 GEMM,
// scales applied in fp32 before the one rounding). Weight values are exact in bf16 (e2m1 x e4m3, e4m3).
void gemv_fp4_x(const bf16* x, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st);
void gemv_fp8_x(const bf16* x, const Fp8W& w, bf16* D, const bf16* C, int M, cudaStream_t st);
void exact_fp4(const bf16* x, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st);
void exact_fp8(const bf16* x, const Fp8W& w, bf16* D, const bf16* C, int M, cudaStream_t st);

// Decode / verify steps of <= GEMV_MAX rows stream the weights through the skinny GEMV (src/gemv.cu: same W4A4 / W8A8
// math, fp32 accumulation); larger steps take the CUTLASS tile GEMMs. GEMV=0 forces CUTLASS everywhere.
inline const bool g_gemv = [] { const char* e = getenv("GEMV"); return !e || atoi(e) != 0; }();
inline void lin8(const Fp8Act& a, const Fp8W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  if (g_gemv && gemv_ok(M, w.K, false)) gemv_fp8(a, w, D, C, M, st);
  else gemm_fp8(a, w, D, C, M, st);
}
inline void lin4(const Fp4Act& a, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  if (g_gemv && w.sfr && gemv_ok(M, w.K, true)) gemv_fp4(a, w, D, C, M, st);
  else gemm_fp4(a, w, D, C, M, st);
}
// exact-preset linears: x is the bf16 activation
// EXACT=1: bf16 activations everywhere (the exact preset). EXACT=2: bf16 activations for steps of <= GEMV_MAX rows
// (decode and verify, where it costs nothing) and the checkpoint's activation quant for larger steps (prefill on the
// FP4 / FP8 tensor cores): the `mixed` preset.
inline const int g_exact_mode = [] { const char* e = getenv("EXACT"); return e ? atoi(e) : 0; }();
inline const bool g_exact = g_exact_mode != 0;
inline bool exact_rows(int M) { return g_exact_mode == 1 || (g_exact_mode == 2 && M <= GEMV_MAX); }
inline void linx8(const bf16* x, const Fp8W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  if (gemv_ok(M, w.K, false)) gemv_fp8_x(x, w, D, C, M, st);
  else exact_fp8(x, w, D, C, M, st);
}
inline void linx4(const bf16* x, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  if (gemv_ok(M, w.K, true)) gemv_fp4_x(x, w, D, C, M, st);
  else exact_fp4(x, w, D, C, M, st);
}

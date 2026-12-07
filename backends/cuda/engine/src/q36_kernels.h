// Qwen3.6-35B-A3B kernels (q36_kernels.cu): routing, the routed experts (exact grouped GEMMs on bf16 tensor cores /
// CUDA cores, ported from ink_kernels.cu with per-row scales so one path serves NVFP4 and FP8 per-channel experts;
// `fast` NVFP4 W4A4 prep for the CUTLASS grouped GEMM), combine, norms, MTP glue. Built with -DQ36 only.
#pragma once
#include "common.h"
#include "kernels.h"

namespace q36 {
constexpr int NE = 256, TOPK = 8, MI = 512;  // routed experts, per token, intermediate size
constexpr int RN = 264;                      // router GEMM rows: 256 experts | shared expert gate | 7 zero rows
constexpr int NL = 40;
}  // namespace q36

namespace q36k {
// A grouped expert GEMM over the pairs (token, k) sorted by expert. Y[pos] = X[row(pos)] . W[e]^T x rs[e][n], bf16.
struct MoeGemm {
  const uint8_t* W = nullptr;  // fp4: packed [E][N][K/2] (low nibble = even k); fp8: e4m3 [E][N][K]
  const uint8_t* S = nullptr;  // fp4: e4m3 block scales, row-major [E][N][K/16]; fp8: unused
  const float* rs = nullptr;   // [E][N] fp32 per output row: fp4 1 / weight_global_scale, fp8 the channel scale
  size_t w_stride = 0, s_stride = 0;  // bytes per expert
  int N = 0, K = 0, fp4 = 1;
  const bf16* X = nullptr;
  int ldx = 0;
  const int* rowmap = nullptr;  // input row of sorted pair pos: rowmap[pos] / rowdiv (null: pos)
  int rowdiv = 1;
  bf16* Y = nullptr;  // [R][N] at the sorted positions; swi: [R][N / 2]
  const int *tiles = nullptr, *ntiles = nullptr;  // tiles[3t] = expert, first pos, count
  int swi = 0;  // fused SwiGLU (rows 2i = gate, 2i + 1 = up: weights interleaved at load); moe_gemv / moe_gemm2
};
void init();  // smem attributes
// logits bf16 [T][RN]: softmax over the 256 expert logits (fp32), top-8 (ties: the lower expert), weights renormalised
// over the 8; sg[t] = sigmoid(logit 256) (the shared expert's gate)
void route(const bf16* lg, int T, int* idx, float* wt, float* sg, cudaStream_t st);
// pairs sorted by expert (stable): offs[NE + 1], perm[pos] = pair, inv[pair] = pos; tiles of <= TM pairs of one expert
void moe_sort(const int* idx, int R, int TM, int* offs, int* perm, int* inv, int* tiles, int* ntiles, cudaStream_t st);
void moe_gemm(const MoeGemm& a, int NB, int maxtiles, cudaStream_t st);    // tensor cores, tiles of 8 NB tokens
void moe_gemm2(const MoeGemm& a, bool swi, int maxtiles, cudaStream_t st); // tensor cores, 128 x 128 tiles (prefill)
void moe_gemv(const MoeGemm& a, int PM, int maxtiles, cudaStream_t st);    // CUDA cores, tiles of <= PM pairs
// h = bf16(bf16(silu(g)) * u) over interleaved [R][2 MI] rows -> [R][MI]
void swiglu(const bf16* GU, bf16* H, int R, cudaStream_t st);
// x[t] = bf16(x[t] + bf16(sum_j wt[t, j] Y[inv[t, j]] + sg[t] S[t])) (fp32 sum, as the Metal moe_combine)
void combine(const bf16* Y, const float* wt, const int* inv, const bf16* S, const float* sg, bf16* x, int T,
             cudaStream_t st);
// y = bf16(rmsnorm(x) * (1 + w)) over HID columns, row strides ldx / ldy (elements)
void rmsnorm(const bf16* x, int ldx, const bf16* w, int M, bf16* y, int ldy, cudaStream_t st);
// NVFP4 quantization of bf16 rows [M][K] with input global scale gin (SF atom layout for M rows)
void quant_fp4(const bf16* x, int M, int K, float gin, uint8_t* q, uint8_t* sf, cudaStream_t st);
// load-time FP8 per-channel quantization of bf16 weights (MTP head): S[n] = amax / 448, Q = e4m3(W / S)
void w8_quant(const bf16* W, int N, int K, fp8* Q, float* S, cudaStream_t st);
// row-major e4m3 block scales [N][K/16] -> CUTLASS SF atom layout (one expert)
void sf_reorder(const uint8_t* src, int N, int K, uint8_t* out, cudaStream_t st);
// `fast`: per expert the pair count and the byte offset of its activation SF group (rows rounded up to 128)
void fast_setup(const int* offs, int K, long long* sfoff, int* cnt, cudaStream_t st);
// `fast`: activation rows in sorted pair order, NVFP4 with their expert's input global scale gin[e]
void fast_quant(const bf16* X, int ldx, const int* rowmap, int rowdiv, const int* idx, const int* perm, const int* offs,
                const long long* sfoff, const float* gin, int R, int K, uint8_t* aq, uint8_t* sfa, cudaStream_t st);
// MTP: out[i] = src[i] >= 0 ? h[src[i]] : prev[-1 - src[i]] (HID columns); prev[slots[i]] = h[rows[i]]
void gather_hid(const int* src, const bf16* h, const bf16* prev, int M, bf16* out, cudaStream_t st);
// argmax of each of M rows of N bf16 logits (row stride N; ties: the lower id)
void argmax_n(const bf16* lg, int M, int N, int* out, cudaStream_t st);
void scatter_prev(const int* slots, const int* rows, const bf16* h, int n, bf16* prev, cudaStream_t st);
}  // namespace q36k

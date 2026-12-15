// EXL3 (exllamav3 trellis format) linears for DeepSeek V4.1. The format: Wq [K, N] fp16 in
// 16x16 tiles, trellis int16 [K/16][N/16][16*bits]; each tile is a circular bitstream of 256*bits bits (MSB-first
// inside little-endian 32-bit words); value p's 16-bit state is the window ending at bit (p+1)*bits; codebook mul1:
// x = state * 0x83DCD12D, h = 1024 + (sum of x's 4 bytes) as fp16, value = fma_fp16(h, 0x1EEE, 0xC931). Value p sits
// at row 2(L%4) + (j&1) + 8((j>>1)&1), column L/4 + 8(j>>2) of the tile (L = p/8, j = p%8): exactly the
// m16n8k16 B-fragment order, so a lane decodes its 8 values straight into registers.
// The linear: y = svh * H128( H128(x * suh) @ Wq ) (H128: normalised Walsh-Hadamard per 128-block, Sylvester order).
// Written from exllamav3 1.6.3 (MIT; ref/exllamav3-1.6.3) and TensorFold's exl3_format.zig (Apache 2.0) as specs.
#pragma once
#include <cuda_fp16.h>
#include "common.h"

// bench knob epoch (DsModel::set_knobs; 1 Dec): per-call knobs (DS_X3_STG*, DS_ATTN_X*, DS_ATTN_INV / DS_FAST) are
// re-read from the environment when it changes, so ds_check can time several variants in one process
extern int ds_knob_epoch;

// One EXL3 linear (or E of them with fixed strides: a layer's routed experts), possibly a tensor-parallel slice.
struct X3W {
  const uint32_t* tr = nullptr;  // tiles [E][K/16][N/16][8*bits] u32
  const half* suh = nullptr;     // [E][K]
  const half* svh = nullptr;     // [E][N]
  int K = 0, N = 0, bits = 0, E = 1;
  int hb = 0;  // half-bits per weight (2 x bits; odd = a half-integer rate, exllamav3 1.7.1, e.g. 5 = 2.5 bits): sets the tile size
  // dense F16 linear instead of a trellis (15 Dec: the 1214 packs keep small linears unquantized): W^T fp16 [K][N]
  // row-major; only x3_linear takes it (the trellis kernels DIE on it); suh / svh / tr unused
  const half* dw = nullptr;
  int cb = 2;  // codebook (exllamav3 numbering): 2 = mul1 (DeepSeek packs), 1 = mcg (GLM-5.3-Flash pack; the development notes)
  // optional second expert set (grouped launches; DS_MOE_FUSE13): job experts e >= e_hi read tr_hi + (e - e_hi) x the
  // same stride (two same-shaped matrices, e.g. w1 and w3, in one launch)
  const uint32_t* tr_hi = nullptr;
  int e_hi = 1 << 30;
  size_t tr_stride() const { return (size_t)(K / 16) * (N / 16) * 4 * hb; }  // u32 words per expert
};

// Grouped work: job j covers rows [row0, row0 + rows) of xh / part, all multiplied by expert e's weights.
struct X3Job {
  int e, row0, rows;
};

// x (bf16 or fp32 [M][ldx]) -> xh fp16 [M][K] = H128(x * suh). rowmap (optional): xh row i reads x row rowmap[i];
// row_e (optional): xh row i uses expert row_e[i]'s suh (else expert 0). nrows_dev (optional): rows beyond *nrows_dev
// are skipped (M is then an upper bound).
void x3_had_in(const void* x, bool xf32, int ldx, int M, const X3W& w, half* xh, cudaStream_t st,
               const int* rowmap = nullptr, const int* row_e = nullptr, const int* nrows_dev = nullptr);

// part[ks][row][N] (fp32) = xh[row] @ Wq_e over split ks of K, for each job (rows <= 16*MT per job pass; longer jobs
// loop). jobs: device array, njobs_dev: device count (or null: njobs_max jobs). ksplit >= 1 is a request: the
// return value is the number of K splits actually written (pass it to x3_had_out).
int x3_mm(const half* xh, const X3W& w, const X3Job* jobs, const int* njobs_dev, int njobs_max, int max_rows,
           float* part, size_t part_split_stride, int ksplit, cudaStream_t st);
// Convenience: one dense linear over M rows (job {0, 0, M}); jobs scratch = a device X3Job slot.
int x3_mm_dense(const half* xh, const X3W& w, int M, float* part, int ksplit, X3Job* job_scratch, cudaStream_t st,
                const X3Job* dense_jobs = nullptr);

// out[row][col] (op)= alpha[row] * svh_e[col] * H128(sum_ks part[ks][row])[col]. out bf16 or fp32 (ldo), accumulate:
// add to out instead of overwriting. alpha / row_e / nrows_dev optional (1, expert 0, M).
void x3_had_out(const float* part, size_t part_split_stride, int ksplit, int M, const X3W& w, void* out, bool of32,
                int ldo, bool accumulate, cudaStream_t st, const float* alpha = nullptr, const int* row_e = nullptr,
                const int* nrows_dev = nullptr);

// Wide path: Wq_e (rotated basis, fp16 [K][N] row-major) -> out; then D fp32 [M][N] = xh @ Wq (CUTLASS fp16 GEMM).
void x3_reconstruct(const X3W& w, int e, half* out, cudaStream_t st);
void x3_gemm_f16(const half* A, const half* B, float* D, int M, int N, int K, cudaStream_t st);

// A whole linear y = x W for M rows, choosing the skinny path (M <= 64) or reconstruct + GEMM. Scratch: xh (M x K
// halves), part (max(ksplit, 1) x M x N floats), wq (K x N halves, wide path only), job (one X3Job).
struct X3Scratch {
  half* xh = nullptr;
  float* part = nullptr;
  half* wq = nullptr;
  X3Job* job = nullptr;
  // optional [65]: {0, 0, M} for M = 0..64, filled once; x3_linear then launches dense passes without a host upload
  // (a capture-safe launch: a pageable host-to-device copy in a CUDA graph would replay from a dead stack address)
  const X3Job* dense_jobs = nullptr;
  size_t xh_elems = 0, part_elems = 0, wq_elems = 0;
};
void x3_linear(const void* x, bool xf32, int ldx, int M, const X3W& w, void* out, bool of32, int ldo, bool accumulate,
               const X3Scratch& s, cudaStream_t st, const float* alpha = nullptr);
int x3_pick_ksplit(int M, const X3W& w);

// Host reference (tests): Wq tile decode to fp16 bits, and the full fp64 dequantization W [K][N]. cb: 2 mul1, 1 mcg.
void x3_host_decode_tile(const uint32_t* tile, int hb, uint16_t out[256], int cb = 2);  // hb: half-bits  // out[row*16+col] fp16 bits
void x3_host_dequant(const uint32_t* tr, const half* suh, const half* svh, int K, int N, int hb, double* W,
                     int cb = 2);

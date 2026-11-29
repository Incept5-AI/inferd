#pragma once
#include <cuda_fp16.h>

#include "kernels.h"

constexpr int GDN_CHUNK = 64;
struct GdnChunkItem {
  int row0, n, scr, pad;
};
struct GdnSeqItem {
  int seq, row0, T, nchunks, scr0, pad0, pad1, pad2;
};

struct GdnChunk {
  static constexpr int NSTAGE = 4;
  int max_items = 0, max_seqs = 0, n_items = 0, n_seqs = 0, n_rows = 0, ring = 0, cur = 0;
  size_t smem = 0;
  float* scratch = nullptr;
  bf16* o_raw = nullptr;
  float *qkn = nullptr, *db = nullptr;
  int use_chunk = 0;
  GdnChunkItem *h_items[NSTAGE] = {}, *d_items = nullptr;
  GdnSeqItem *h_seqs[NSTAGE] = {}, *d_seqs = nullptr;
  int *h_rows[NSTAGE] = {}, *d_rows = nullptr;
  cudaEvent_t ev[NSTAGE] = {};
  void init(int max_rows, int max_seqs);
  void plan(const std::vector<int>& row0, const std::vector<int>& T, const std::vector<char>& eligible, cudaStream_t st);
  void run(const StepDev& sd, const bf16* conv_out, const bf16* ab, const bf16* z, int ldz, const float* negA,
           const float* dtb, const bf16* normw, void* state, int state_dtype, bf16* out, cudaStream_t st);
};

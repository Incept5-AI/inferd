#pragma once
#include "kernels.h"

struct StepHost;

struct AttnItem {  // one CTA
  int seq, kvh, row0, nrows, kbeg, kend, part, pad;
};
struct AttnComb {  // one split group to merge
  int seq, kvh, row0, nrows, part0, nsplit, pad0, pad1;
};

struct Attention {
  int max_items = 0, max_parts = 0, n_items = 0, n_comb = 0;
  static constexpr int NSTAGE = 4;
  AttnItem *h_items_r[NSTAGE] = {}, *h_items = nullptr, *d_items = nullptr;
  AttnComb *h_comb_r[NSTAGE] = {}, *h_comb = nullptr, *d_comb = nullptr;
  cudaEvent_t ev[NSTAGE] = {};
  int ring = 0, cur = 0;
  int sparse_from = 1 << 30;  // QSA: rows at positions >= this read ~sparse_from+1 keys (planning estimate)
  float *part_o = nullptr, *part_ml = nullptr;
  // pad n_items / n_comb up to a multiple of this with empty entries (nrows 0, no work): launch shapes that change
  // rarely, so CUDA graphs of a step stay valid as the context grows (Flash-Next FN_GRAPH). 0 = off.
  int pad_to = 0;
  void init(int max_items, int max_parts);
  void plan(const StepHost& hs, int n_sm);  // host: build work list (same for every attention layer of a step)
  void upload(cudaStream_t st);
  void run(const StepDev& sd, const bf16* q, const bf16* qkv, const void* kc, const void* vc, bf16* out, bool fp8kv,
           float kscale, float vscale, cudaStream_t st, const uint32_t* sel = nullptr, const int* nbr = nullptr,
           int selw = 0);
};

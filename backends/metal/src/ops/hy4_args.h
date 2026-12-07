// Kernel argument structs shared by kernels/model/hy4.metal and the host (src/ops/*.h, src/hy4.h). Plain ints and floats
// only, so the layout is identical in Metal and C++. One struct per op family (refactor/02-ops-kernels.md §2).
#pragma once

// A ragged step (as inferd's set_batch / Spark's StepHost): R rows from S sequences. Device tables:
// rseq[R] (sequence of the row), rpos[R] (absolute position), and per sequence sp0[S] (first position this step),
// sn[S] (rows this step), btab[S][bstride] (paged caches: 32 token rows per block, 8 pooled groups per block).
struct HyStep {
  int R, S, bstride, pad;
};

// RMSNorm over rows of D: out = w * (x * rsqrt(mean(x^2) + eps)); optional second input added first (add != 0).
struct HyNorm {
  int R, D, in_stride, out_stride, add;
  float eps;
};

// Hyper-connection (iHC, HYV4FlashHyperConnection / HyperHead): M mixes (8: pre + post, 4: head) over 4 streams.
struct HyHc {
  int R, D, M, pad;
  float eps_norm, eps_hc, mag, pad2;
};

// Latent MQA (gated MLA with sinks). Q rows [R][H][dl + dr] f32 (absorbed nope part + roped part), cache rows
// [ncache][dl + dr] bf16, out [R][H][dl] f32. mode 0: dense causal; 1: sliding window (window keys, self included);
// 2: per-row group selection (selc[r] < 0: dense; else selc[r] groups of 4 keys in sel[r][...], ascending, the
// query's own group last).
struct HyMla {
  int R, H, dn, dr, dv, dl, mode, window, sel_stride, pad;
  float scale;
};

// Compressed indexer (r = 4 gated key pooling, 16 x 128 heads, top 511 closed groups + own group).
struct HyIdx {
  int R, S, H, Dh, rope, G_stride, topk, sel_stride;
  float wscale, eps;
};

// MoE router (sigmoid + correction bias, top-k, renormalised, x scale) and expert glue.
struct HyMoe {
  int R, D, E, K, I, n, pad, pad2;
  float scale, limit;
};

// Elementwise / glue ops.
struct HyEw {
  int R, D, n, stride;
  float f;
};

// Engram mixing into the 4 streams (HYV4FlashEngramLayer.forward after the hashed lookup).
struct HyEngram {
  int R, D, pad, pad2;
  float eps;
};

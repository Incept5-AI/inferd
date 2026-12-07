// Argument structs shared by kernels/model/inkling.metal and src/models/inkling/ (Inkling 2 Mini, 22 Nov 2026).
// Plain structs of int/float only: the same layout in Metal and C++.
#pragma once

// Per-row step tables (buffers): rseq[r] = the row's sequence index in the step, rpos[r] = its position,
// rloc[r] = its index inside its sequence's rows of this step; per sequence: srow0[s] (first row), sn[s] (rows),
// sslot[s] (cache slot).

struct InkRow { int T, D; float eps; int nb, Q, blk_stride, out_stride; };     // attn-res, rmsnorm, embed
struct InkMv { int M, N, K, lda, ldc; };                                         // bf16 GEMV
struct InkGate { int T, D, R; float eps; };                                      // loop message gates
struct InkQ { int T, H, Dh, Dr, ldq, ldr; float thr_q, thr_r, alpha, n_floor; int logscale; };
// KV conv: lin = the K/V linear outputs (row stride ld; the dynamic conv taps at column dyn_off of the same rows),
// conv state [slot][app][3][C] f32, cache rows [slot][cap][Hkv][Dh] bf16 (ring: cap = ring size, row = pos % cap).
struct InkKv { int T, C, ld, dyn, dyn_off, Hkv, Dh, app, napps, cap, is_key; float thr, eps, div; };
struct InkConv { int T, C, app, napps, add; float div; };                         // post-attn / post-mlp conv
// conv state update; trows > 0: sequences with stape[s] >= 0 write their rows to the tape (drafted verify) instead
struct InkState { int S, C, ld, app, napps, kind, trows, tD; };
struct InkAttn { int T, H, Hkv, Dh, Dr, rel_extent, window, cap, ldg, gate_off, sink_off, app, napps; float scale; };
struct InkRoute { int T, D, E, K; float route_scale; };
struct InkAct { int R, I; float cap_g, cap_u; };
struct InkComb { int T, D, K, sorted; };
struct InkCap { int n, ld; float cap; };
// Split-K attention: nsplit chunks of `chunk` keys per row (a row's split boundaries depend only on its own position:
// every batch composition and chunking computes a row alike), then the in-order combine with the sink and gate.
struct InkSplit { int T, H, Hkv, Dh, Dr, rel_extent, window, cap, nsplit, chunk; float scale; };
struct InkComb2 { int T, H, Dh, nsplit, ldg, gate_off, sink_off; };
struct InkTile { int H, Hkv, Dh, Dr, rel_extent, window, cap, ldg, gate_off, sink_off; float scale; };
// NAX prefill attention (ink_attn_nax): blocks of up to 16 rows x the 3 query heads of a KV head = 48 packed rows.
// qp: per block and KV head, Q packed transposed [Dh][48] bf16 (hi; then lo at + qlo elements when QHL).
struct InkNax { int H, Hkv, Dh, Dr, rel_extent, window, cap, ldg, gate_off, sink_off, qlo; float scale; };
// Fused row kernel (ink_rowfuse, IDEAS #26 fusion): [post conv -> P] [copy P to a block] attnres (Q queries over nb
// blocks + P) [-> O] [RMS norm of each output with its gamma -> bf16 (+ f32 for the first)]. Same arithmetic as
// ink_post_conv, ink_attnres and ink_rmsnorm run in sequence.
struct InkFuse {
  int T, D; float eps; int nb, Q, blk_stride, out_stride;  // attnres (as InkRow)
  int conv, add, app, napps; float cdiv;                    // post conv: P = (add ? base : 0) + conv(X)
  int copy_off;                                             // >= 0: also write P to blocks + copy_off floats
  int write_o, norm, norm_f32;                              // outputs
};

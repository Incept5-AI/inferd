// Argument structs shared by kernels/model/nemochonk.metal and src/models/nemochonk/model.h (Mistral NemoChonk,
// lane nemochonk, 17 Dec 2026). Plain structs of int/float only: the same layout in Metal and C++.
#pragma once

struct NcMv { int M, N, K, lda, ldc; };  // bf16 GEMV: C[m][n] = sum_k A[m][k] W[n][k]
// Wide residual (3 streams, f32 [T][3][D]): read = sum_s rw[s] S[s], then RMS norm x w -> bf16 [T][D]
struct NcRead { int T, D; float eps, r0, r1, r2; };
// write: S[s] = S[s] ret[s] + wr[s] (U0 + U1), U0 / U1 bf16 [T][D] (n_upd 1 or 2)
struct NcWrite { int T, D, n_upd; float w0, w1, w2, k0, k1, k2; };
struct NcEmbed { int T, D; };
// GDP short conv over C channels: in bf16 rows (stride ld), state f32 [3][C] (oldest first), out f32 [T][C]
struct NcConv { int T, C, ld; };
// GDP gates and norms: H heads, dk 128, dv 64, NH Householder steps. Gate logits at column goff of the projection
// rows (stride ld): beta [H][NH] at boff, decay [H] at doff, output gate [H dv] at zoff.
// tape: 1 = the scan also writes the state after every row of the step's first sequence to tape [row][H][dv][dk]
// (speculative verify: the accepted prefix's state is copied back from it)
struct NcGdp { int T, H, dk, dv, NH, ld, boff, doff, zoff; float scale, eps; int tape; float glo; };  // glo < 0: g clamped to [glo, 0] (Flash: -20)
// Dense causal attention, one sequence: q rows [T][H][Dh] (stride ldq), cache [pos][Dh] bf16 (1 KV head)
struct NcAttn { int T, H, Dh, ctx, ldq; float scale; };
struct NcKv { int T, Dh, ctx, ld, koff, voff; };
struct NcAct { int n, ld, cols; float clamp; };
struct NcRoute { int T, E, K; float scale; int logit; };  // logit: the router bias is added to the logit (Flash), else to the sigmoid score (Nano)
struct NcComb { int T, L, K; float eps; };
// DSA lightning indexer (contexts past topk keys): LayerNorm with bias; per-key scores sum_h w_h relu(q_h . k);
// per-row top-k key list (ascending key order) for the sparse attention.
struct NcLn { int T, D, ld; float eps; };
struct NcIx { int T, ldq, ldk, ctx; float wscale; int nh; };  // nh indexer heads (Nano 4, Flash 8)
struct NcSel { int T, topk, ctx; };
// Ragged steps: per row int4 {slot, pos, index in its sequence, sequence}; per sequence int4 {first row, rows, slot, 0}.
// MTP drafter: RMS norm of bf16 / f32 rows into a strided bf16 output; f32 residual updates
struct NcRms { int T, D, ldx, ldy; float eps; };
// fused wide-residual write + up to 2 reads (exact: nc_write's then nc_read's arithmetic per element, same thread map)
struct NcWR { int T, D, n_upd, nread; float w0, w1, w2, k0, k1, k2, eps, a0, a1, a2, b0, b1, b2; };

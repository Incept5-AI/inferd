// DeepSeek V4.1 kernels (ds_kernels.cu): first-light versions, exact fp32 arithmetic, fixed summation orders.
// Row tables (device, per step): rpos[row], rseq[row]; per sequence sslot, srow0 (first row), sctx0 (first position),
// send (position after its last row = ctx0 + rows).
#pragma once
#include <cuda_fp16.h>
#include "common.h"

struct DsRows {  // device row / sequence tables of a step
  const int *rpos, *rseq, *sslot, *srow0, *sctx0, *send;
  // paged compressed rows (30 Nov): sequence s's pages are pt[spt[s] + i] for positions [i * PG, (i + 1) * PG); a source
  // of ratio q keeps rpp = PG / q rows per page, so its row j is at page pt[spt[s] + j / rpp], row j % rpp
  const int *pt, *spt;
};
// address of compressed row j of sequence s in a paged store (rpp rows of dim per page)
__device__ __forceinline__ size_t ds_prow(const DsRows& r, int s, int j, int rpp, int dim) {
  return ((size_t)r.pt[r.spt[s] + j / rpp] * rpp + j % rpp) * dim;
}

void ds_embed(const int* tok, const bf16* embed, bf16* hs, int M, cudaStream_t st);
// mHC for one sublayer + collapse + RMSNorm: mix_out[row] = pre4 | post4 | comb16 from hs (if fn), x = norm(sum_s
// pre_in[s] h_s) * w (pre_in null: stream 0). pre_in row stride 24 (a mix buffer).
// mtmp (optional, [M][24] fp32): with DS_HC_SPLIT=n and M <= n the mixes are computed on 3 CTAs a row (bit-identical)
void ds_hc(const bf16* hs, int M, const float* fn, const float* scale, const float* base, const float* pre_in,
           const bf16* norm_w, bf16* x, float* mix_out, cudaStream_t st, float* mtmp = nullptr);
// DS_HC_SIDE: ds_hc split over two streams (mixes on st_side, collapse + norm on st); wait for `done` before mix_out
void ds_hc_side(const bf16* hs, int M, const float* fn, const float* scale, const float* base, const float* pre_in,
                const bf16* norm_w, bf16* x, float* mix_out, cudaStream_t st, float* mtmp, cudaStream_t st_side,
                cudaEvent_t ready, cudaEvent_t done);
// h_t = bf16(post_t * bf16(y) + sum_s comb[s][t] h_s), y fp32 [M][D]
void ds_expand(bf16* hs, const float* y, const float* mix, int M, cudaStream_t st);
void ds_rmsnorm(const bf16* x, int ldx, bf16* y, int ldy, const bf16* w, int M, int n, cudaStream_t st);
// RoPE on the last 64 dims of each head: x [rows][heads][dim] (in place, or to dst rows dst_row[i] * dst_ld);
// position of row i = pos[rowmap ? rowmap[i] : i] (/ ratio * ratio if ratio > 1); table [ctx][64] cos | sin.
void ds_rope(bf16* x, int rows, int heads, int dim, const int* pos, const int* rowmap, int ratio, const float* table,
             bool inverse, cudaStream_t st);
// RoPE (as above, 1 head) and scatter into the paged store: row pos / ratio of the row's sequence = rope(src row i)
void ds_rope_store(const bf16* src, int rows, int dim, const int* rowmap, const DsRows& r, int ratio,
                   const float* table, bool rope, bf16* dst, int rpp, cudaStream_t st);
// DS_KV8 (fast preset only; ds-conc 15 Dec): the compressed rows of the pool as FP8 E4M3 with one fp32 scale a row
// (amax / 448), rows of DS_KV8_ROW bytes (512 codes, the scale, padding). The kernels take such a pool as its base pointer
// with bit 0 set; ds_rope_store8 writes rows (RoPE applied, rounded to bf16, then quantized). Index keys stay bf16.
constexpr int DS_KV8_ROW = 512 + 16;
void ds_rope_store8(const bf16* src, int rows, const int* rowmap, const DsRows& r, int ratio, const float* table,
                    uint8_t* dst, int rpp, cudaStream_t st);
// Ratio-2 compressor: for each listed row (odd position p), latent = sum_i kv_i softmax_i(sc) over (p-1, p) (p-1 from
// the previous row of the step or the slot's pending row), RMSNorm(w) -> bf16 lat[i]. Then every sequence whose last
// row has an even position stows that row's kv / sc as the slot's pending row.
void ds_compress2(const float* kv, const float* sc, const int* rows, int n, const DsRows& r, int S, float* pend_kv,
                  float* pend_sc, const bf16* norm_w, bf16* lat, cudaStream_t st);
// y [M][N] fp32 = x (bf16 [M][K]) . W (fp16 [N][K]) in fp32
void ds_gemv_f16(const bf16* x, int ldx, const half* W, float* y, int M, int N, int K, cudaStream_t st);
// The indexer runs on a tile of rows [row0, row0 + M) at a time; sc holds the tile only (sc row i = step row row0 + i),
// so the score scratch is bounded by DS_ISC_MB instead of rows x MAX_CTX (30 Nov). topk / cand rows are global.
// Indexer scores: s[row][t] = sum_h relu(q_h . k_t) w_h (w = bf16(raw) * scale), t < nkeys(row) = send / ratio;
// -inf for t >= (pos + 1) / ratio or outside the candidate blocks (cand: [rows][cblk_ld] 32-bit words, one bit per
// block of 8 keys; may be null).
void ds_iscore(const bf16* qi, const float* wraw, const bf16* ikey, int rpp, const DsRows& r, int ratio,
               const uint32_t* cand, int cblk_ld, float* sc, int ld_sc, int row0, int M, int max_keys, cudaStream_t st);
// Top-k: per row k = min(512, nkeys), sorted ascending, entries >= (pos + 1) / ratio -> -1, padded with -1.
void ds_topk(const float* sc, int ld_sc, const DsRows& r, int ratio, int* topk, int row0, int M, cudaStream_t st);
// Candidate blocks (layer 20): per row the top 2048 blocks of 8 (block max; the row's last block pinned), bits.
void ds_cand(const float* sc, int ld_sc, const DsRows& r, int ratio, uint32_t* cand, int cblk_ld, int row0, int M,
             cudaStream_t st);
// Sparse attention core: o [M][Hl][512] bf16 (inverse RoPE applied) over the window (this step's kvw rows and the
// ring) and the top-k pool rows (pool null or topk null: window only), sinks, scale 512^-0.5.
void ds_attn(const bf16* q, const bf16* kvw, const bf16* ring_l, const bf16* pool, int rpp, const int* topk,
             const float* sink, const DsRows& r, const float* table, int Hl, int max_slots, bf16* o, int M,
             cudaStream_t st, float* part = nullptr, size_t part_elems = 0);  // part: DS_ATTN_SPLIT scratch (fp32)
// Ring update after attention: ring_l[slot][pos % 128] = kvw[row] for the last 128 rows of each sequence.
void ds_ring_store(const bf16* kvw, bf16* ring_l, const DsRows& r, int M, cudaStream_t st);
// MoE routing: rlog [M][384] -> sel [M][6], wts [M][6] (sqrt softplus, bias selects, normalised x 1.5)
void ds_route(const float* rlog, const float* bias, int* sel, float* wts, int M, cudaStream_t st);
// ds-vision: ds_route with bias_vl on the rows whose flag vlf[row] is set (image-span rows)
void ds_route_vl(const float* rlog, const float* bias, const float* bias_vl, const int* vlf, int* sel, float* wts, int M,
                 cudaStream_t st);
// Expert grouping: pairs (row, slot) sorted by expert: pair_row / pair_e / pair_w [P], pos_of [M*6] = pair index,
// jobs (X3Job {e, first pair, count}) for experts with pairs, njobs. cnt / offs scratch [384].
struct X3Job;
void ds_moe_group(const int* sel, const float* wts, int M, int* cnt, int* offs, int* pair_row, int* pair_e,
                  float* pair_w, int* pos_of, X3Job* jobs, int* njobs, cudaStream_t st);
// DS_L2PF: prefetch [p, p + bytes) into L2 (cp.async.bulk.prefetch; a hint, no data movement visible to kernels)
void ds_l2_prefetch(const void* p, size_t bytes, cudaStream_t st);
// DS_MOE_FUSE13: out = jobs, then the same jobs with experts + e_hi and rows + P (w3 in the w1 launch); nout = 2 nj
void ds_moe_dup_jobs(const X3Job* jobs, const int* njobs, X3Job* out, int* nout, int e_hi, int P, cudaStream_t st);
// act = bf16(silu(min(g, 10)) * clip(u, +-10) * w[row]) (w null: 1)
void ds_swiglu(const bf16* g, const bf16* u, const float* w, bf16* act, int rows, int n, cudaStream_t st);
// out[row] (fp32) += sum_slot y[pos_of[row * 6 + slot]] (each term rounded to bf16 first if round_terms)
void ds_moe_combine(const float* y, const int* pos_of, float* out, int M, bool round_terms, cudaStream_t st);
void ds_round_bf16(float* y, size_t n, cudaStream_t st);  // y = fp32(bf16(y)) in place
// Engram: rows u8 [M][24][256 + 8] (e4m3 values | ue8m0 scales) -> emb bf16 [M][6144]
void ds_eng_dequant(const uint8_t* rows, bf16* emb, int M, cudaStream_t st);
// Engram gate: per stream s: h_s += sigmoid(signed sqrt dot) * value (kv bf16 [M][5 D] = key_0..3 | value)
void ds_eng_gate(bf16* hs, const bf16* kv, const float* qk, int M, cudaStream_t st);
void ds_argmax(const float* logits, int V, int n, int* out, cudaStream_t st);
void ds_gather_rows(const bf16* x, int ld, const int* rows, int n, bf16* y, cudaStream_t st);

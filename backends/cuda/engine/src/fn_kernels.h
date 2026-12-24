// Qwen3.8-Flash-Next (qwen4_exp) kernels: hyper-connections, MXFP8 activation quant, MoE routing/permute/combine,
// the n-gram PLE layer. Built only with -DFN (HID = 2560).
#pragma once
#include "kernels.h"

constexpr int FN_IMAGE_TOKEN = 248056;  // config image_token_id (PLE input for image rows)
constexpr int HC = 4, HCW = HC * HID;  // 4 residual streams of HID
#ifdef Q4
constexpr int HC_LR = 256, HC_DN = 264;
constexpr int NEXP = 256, TOPK = 8, MOE_I = 512, ROUTER_N = 264;
constexpr int PLE_H = 16, PLE_DH = 128, PLE_SHARD = 1250028, PLE_NSHARD = 128, PLE_HIST = 9, PLE_RAW = 128, PLE_ROWB = 128;
#else
constexpr int HC_LR = 320, HC_DN = 328;  // low-rank mix width; down GEMM N = 320 (mix) + 4 (inject) + 4 pad
constexpr int NEXP = 512, TOPK = 10, MOE_I = 640, ROUTER_N = 520;  // router GEMM N = 512 experts + shared gate + pad
constexpr int PLE_H = 16, PLE_DH = 160, PLE_SHARD = 2500012, PLE_NSHARD = 128, PLE_HIST = 9, PLE_RAW = 96, PLE_ROWB = 80;
#endif
constexpr int GDN_N = AB_LD;  // fused in_proj_qkv | in_proj_z | in_proj_b | in_proj_a output width (16480)

// hs [M][HCW] bf16 = embedding repeated over the 4 streams
void k_fn_embed(const int* tok, const bf16* E, bf16* hs, int M, cudaStream_t st);
// nrm = bf16(rmsnorm per 2560-group(hs) * (1 + w)); w fp32 [HCW]
void k_hc_norm(const bf16* hs, const float* w, int M, bf16* nrm, cudaStream_t st);
// u = bf16(silu(dn[:, :320] / 4))
void k_hc_mid(const bf16* dn, int M, bf16* u, cudaStream_t st);
// mixed = bf16(mean_s(bf16(sigmoid(up_s)) * nrm_s)); also MXFP8 quant of mixed (q/sf, may be null) and
// inj[M][4] = 2 * sigmoid(dn[:, 320+s] / 4) when inj != null
void k_hc_mix(const bf16* nrm, const bf16* up, const bf16* dn, int M, bf16* mixed, fp8* q, uint8_t* sf, float* inj,
              cudaStream_t st);
// hs_s = bf16(hs_s + bf16(out * inj_s))
void k_hc_inject(bf16* hs, const bf16* out, const float* inj, int M, cudaStream_t st);
void k_hc_inject_norm(bf16* hs, const bf16* out, const float* inj, const float* w, int M, bf16* nrm, cudaStream_t st);
// MXFP8 activation quant of x [M][K] (K % 32 == 0) into the Sm1xx MX layout
void k_quant_mx8(const bf16* x, int ldx, int M, int K, fp8* q, uint8_t* sf, cudaStream_t st);
// shared expert: q/sf = mx8(bf16(bf16(silu(g)) * u)) for gu [M][2*I] = gate | up
void k_silu_mul_mx8(const bf16* gu, int M, int I, fp8* q, uint8_t* sf, cudaStream_t st);

// ---- MoE (routed experts, grouped NVFP4)
// logits [M][ROUTER_N] bf16: softmax over 512, top-10, renormalised (bf16-rounded weights); sg = bf16 sigmoid of
// column 512 (shared expert gate). cnt[NEXP] must be zeroed before (k_moe_route adds to it).
void k_moe_route(const bf16* logits, int M, int* ids, float* w, float* sg, int* cnt, cudaStream_t st);
// prefix sums: offs[NEXP+1] rows, sfo13 / sfo2 byte offsets of each expert's activation scale-factor block for
// K = 2560 / 640 (128-row atoms); zeroes cur[NEXP]
void k_moe_offsets(const int* cnt, int* offs, long long* sfo13, long long* sfo2, int* cur, cudaStream_t st);
// permute + NVFP4-quantize each (token, k) row with its expert's input global scale; perm[M*TOPK] = row, rowexp[row] = e
// (expert parallel: only experts in [e0, e1) are gathered / activated / combined on this rank)
void k_moe_gather(const bf16* x, const int* ids, const int* offs, int* cur, const float* gin13, int M, uint8_t* aq,
                  uint8_t* sfa, const long long* sfo13, int* perm, int* rowexp, int e0, int e1, cudaStream_t st);
// per permuted row: h = bf16(bf16(silu(g)) * u), NVFP4 with the expert's down input scale (rows >= offs[NEXP] skip)
void k_moe_act(const bf16* g1, const int* rowexp, const int* offs, const float* gin2, int maxrows, uint8_t* aq,
               uint8_t* sfa, const long long* sfo2, int e0, int e1, cudaStream_t st);
// out[t] = bf16(sum_k w_k * Y[perm[t,k]] + bf16(sg_t * S_t))
// (S may be null: no shared expert term on this rank)
void k_moe_combine(const bf16* Y, const int* perm, const float* w, const bf16* S, const float* sg, const int* ids,
                   int e0, int e1, int M, bf16* out, cudaStream_t st);

// MTP head, exact route (MTP_BF16=1): the checkpoint's MTP experts are W4A16_NVFP4 (bf16 activations). Per (token, k)
// pair a = t*TOPK+k with expert e = ids[a]: g1[a] = bf16(x[t] . W13[e]^T) (gate | up), y[a] = bf16(act(g1[a]) . W2[e]^T)
// with act = bf16(bf16(silu(g)) * u). Weights packed e2m1 (low nibble first) [E][N][K/2], plain row-major e4m3 block
// scales [E][N][K/16], fp32 weight_scale_2 per expert; fp32 accumulation. Combine with k_moe_combine and perm = iota.
void k_w4a16_experts(const bf16* x, int M, const int* ids, const uint8_t* w13, const uint8_t* sf13, const float* ws13,
                     const uint8_t* w2, const uint8_t* sf2, const float* ws2, bf16* g1, bf16* y, cudaStream_t st);

// Expert-grouped variant (same results up to fp32 summation order): offs = k_moe_offsets of the routed counts (cur zeroed
// by it); list [M*TOPK], active [NEXP], nact [1] scratch. y rows stay in (token, k) order.
void k_w4a16_experts_grouped(const bf16* x, int M, const int* ids, const int* offs, int* cur, int* list, int* active,
                             int* nact, const uint8_t* w13, const uint8_t* sf13, const float* ws13, const uint8_t* w2,
                             const uint8_t* sf2, const float* ws2, bf16* g1, bf16* y, cudaStream_t st);

// ---- PLE (n-gram embedding layer)
// raw [M][PLE_H][96] bytes (80 fp4 bytes + 10 e4m3 block scales + pad), gathered on the host -> emb [M][2560] bf16
void k_ple_dequant(const uint8_t* raw, float g, int M, bf16* emb, cudaStream_t st);
// kv [M][HCW + HID] (key | value), hs (layer input) -> gv (gated value) and gvn (norm_conv(gv)), both [M][HCW]
void k_ple_gate(const bf16* kv, const bf16* hs, const float* wk, const float* wq, const float* wc, int M, bf16* gv,
                bf16* gvn, cudaStream_t st);
// dilated (3) depthwise conv, kernel 4, state = last 9 inputs: out = silu(conv(gvn)); then hs = bf16(hs + bf16(gv + out))
void k_ple_conv_add(const StepDev& sd, const bf16* gvn, const bf16* gv, const bf16* w, bf16* cs, bf16* pconv,
                    bf16* hist, bf16* hs, cudaStream_t st);

// ---- NVFP4-CSF scale decoding (load time): fixed [rows/16][16*(1+cols/2)], exceptions u32 (pos:24 | value:8)
// -> e4m3 scale bytes at out + sf_off(row + row0, col) (Sm1xx atom layout for a K = 16*cols matrix)
void k_csf_decode(const uint8_t* fixed, const uint32_t* exc, int nexc, int rows, int cols, int row0, uint8_t* out,
                  cudaStream_t st);
// plain [rows][cols] e4m3 scales -> atom layout (MTP experts, PLE-free paths)
void k_sf_reorder(const uint8_t* src, int rows, int cols, int row0, uint8_t* out, cudaStream_t st);
// MX ue8m0 [rows][K/32] -> atom layout (vec 32)
void k_sf32_reorder(const uint8_t* src, int rows, int K, int row0, uint8_t* out, cudaStream_t st);

// ---- QSA indexer (sparse attention selection). Caches per attention layer: idxk [pages][PAGE][128] raw indexer keys,
// cbk [pages][PAGE/4][128] compressed (mean of 4, k_layernorm, rope at the block start) keys of complete blocks.
constexpr int QSA_RATIO = 4, QSA_TOPB = 512;  // budget 2048 tokens = 512 blocks of 4
void k_idx_prep(const StepDev& sd, const bf16* qkv, const bf16* iqn, bf16* iq, bf16* idxk, cudaStream_t st);
void k_idx_compress(const StepDev& sd, const bf16* idxk, const bf16* ikn, bf16* cbk, cudaStream_t st);
// per row: nbr[r] = complete blocks when > 512 (sparse; sel bitmap [r][selw] has the top-512), else -1 (dense)
void k_idx_select(const StepDev& sd, const bf16* iq, const bf16* cbk, float* scores, int maxb, uint32_t* sel, int selw,
                  int* nbr, cudaStream_t st);

// ---- MTP head
// per row of logits [n][V]: am = argmax, prob = softmax probability of it (terms more than 16 below the max are skipped)
void k_argmax_prob(const bf16* logits, int n, int V, int* am, float* prob, cudaStream_t st);
// y = bf16(rmsnorm over all N (single group) * (1 + w)), w bf16 [N]
void k_rms_full(const bf16* x, const bf16* w, int M, int N, bf16* y, cudaStream_t st);
// out[r][s*HID + c] = bf16(ph[r][s][c] + pe[r][c])   (ph = fc_hidden of the 4 normalized streams, pe = fc_embedding)
void k_mtp_combine(const bf16* ph, const bf16* pe, int M, bf16* out, cudaStream_t st);
// hid[j] = src[j] >= 0 ? hs[src[j]] : prev[-1 - src[j]]   (rows of HCW)
void k_gather_hid(const int* src, const bf16* hs, const bf16* prev, int M, bf16* hid, cudaStream_t st);
// prev[slot[j]] = hs[row[j]]
void k_scatter_prev(const int* slot, const int* row, const bf16* hs, int n, bf16* prev, cudaStream_t st);

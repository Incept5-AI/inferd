#pragma once
#include "common.h"

// Per-step ragged batch description (device pointers). Rows of one sequence are contiguous.
struct StepDev {
  int M = 0;               // rows (tokens) in this step
  int nseq = 0;            // sequences in this step
  int* row_seq = nullptr;  // [M] sequence index (0..nseq-1)
  int* row_pos = nullptr;  // [M] absolute position of the token
  int* seq_slot = nullptr; // [nseq] state slot
  int* seq_row0 = nullptr; // [nseq+1] first row of each sequence (cu_seqlens)
  int* seq_ctx0 = nullptr; // [nseq] tokens already cached before this step
  int* block_table = nullptr;  // [slots][max_pages] KV page ids, indexed by slot
  int max_pages = 0;
  int max_T = 0;           // max rows of any sequence in the step (host-known)
  // speculative verify (lazy GDN commit): a spec sequence does not commit its rows' state; it leaves them pending.
  // Every step first folds a sequence's npend pending rows (the accepted prefix of its last verify) into the state.
  int* seq_spec = nullptr;   // [nseq] 1 = verify rows (keep pending), 0 = commit
  int* seq_npend = nullptr;  // [nseq] pending rows to fold first
  int* seq_chunked = nullptr;  // [nseq] 1 = GDN runs the chunked (prefill) path for this sequence
  int* row_rope3 = nullptr;    // [M][3] (t, h, w) M-RoPE positions (image requests), nullptr: row_pos for all three
  int* row_rope3s = nullptr;   // Flash-Next: [M][3] positions of row_pos - 3 (QSA block start), with row_rope3
};
constexpr int MAXP = 16;     // max verify rows per sequence (pending capacity)
constexpr int PEND_W = 2 * 128 + 2;  // pending row per v-head: k(128, normalised), v(128), decay, beta

#if defined(Q4)  // Qwen4-35B-A3B (qwen4_moe: the qwen4_exp architecture at 2048; built with -DFN -DQ4)
constexpr int HID = 2048, VOCAB = 248320, INTER = 512;
constexpr int GDN_KH = 16, GDN_VH = 32, GDN_DK = 128, GDN_DV = 128, GDN_CONV = 8192, GDN_Z = 4096;
constexpr int ATT_QH = 16, ATT_KVH = 2, ATT_D = 256, ATT_ROT = 64;
constexpr int IDX_H = 4, IDX_D = 128;
constexpr int ATT_RW = ATT_QH * 2 * ATT_D + 2 * ATT_KVH * ATT_D + (IDX_H + 1) * IDX_D;
__device__ __forceinline__ float gdn_gate(float z) { return 1.f / (1.f + __expf(-z)); }  // output_gate_type sigmoid
constexpr int AB_LD = GDN_CONV + GDN_Z + 2 * GDN_VH;
#elif defined(FN)  // Qwen3.8-Flash-Next (qwen4_exp)
constexpr int HID = 2560, VOCAB = 248320, INTER = 640;
constexpr int GDN_KH = 16, GDN_VH = 48, GDN_DK = 128, GDN_DV = 128, GDN_CONV = 10240, GDN_Z = 6144;
constexpr int ATT_QH = 24, ATT_KVH = 2, ATT_D = 256, ATT_ROT = 64;
constexpr int IDX_H = 4, IDX_D = 128;  // QSA indexer: 4 query heads, 1 key head of 128 (appended to the qkv row)
constexpr int ATT_RW = ATT_QH * 2 * ATT_D + 2 * ATT_KVH * ATT_D + (IDX_H + 1) * IDX_D;
__device__ __forceinline__ float gdn_gate(float z) { return 1.f / (1.f + __expf(-z)); }  // output_gate_type sigmoid
constexpr int AB_LD = GDN_CONV + GDN_Z + 2 * GDN_VH;  // b|a live at the end of the fused in_proj (qkv|z|b|a) row
#elif defined(Q36)  // Qwen3.6-35B-A3B (qwen3_5_moe, the development notes): INTER is the shared expert's intermediate size
constexpr int HID = 2048, VOCAB = 248320, INTER = 512;
constexpr int GDN_KH = 16, GDN_VH = 32, GDN_DK = 128, GDN_DV = 128, GDN_CONV = 8192, GDN_Z = 4096;
constexpr int ATT_QH = 16, ATT_KVH = 2, ATT_D = 256, ATT_ROT = 64;
constexpr int ATT_RW = ATT_QH * 2 * ATT_D + 2 * ATT_KVH * ATT_D;
__device__ __forceinline__ float gdn_gate(float z) { return z / (1.f + __expf(-z)); }  // silu
constexpr int AB_LD = 2 * GDN_VH;
#else  // Qwen3.8-27B
constexpr int HID = 5120, VOCAB = 248320, INTER = 17408;
constexpr int GDN_KH = 16, GDN_VH = 48, GDN_DK = 128, GDN_DV = 128, GDN_CONV = 10240, GDN_Z = 6144;
constexpr int ATT_QH = 24, ATT_KVH = 4, ATT_D = 256, ATT_ROT = 64;
constexpr int ATT_RW = ATT_QH * 2 * ATT_D + 2 * ATT_KVH * ATT_D;
__device__ __forceinline__ float gdn_gate(float z) { return z / (1.f + __expf(-z)); }  // silu
constexpr int AB_LD = 2 * GDN_VH;
#endif
constexpr int PAGE = 64;  // tokens per KV page

void k_embed(const int* tok, const bf16* E, bf16* x, int M, cudaStream_t st);
// y = bf16(rmsnorm(x)*(1+w)); optional bf16 copy, fp8 per-row quant or nvfp4 quant
void k_rmsnorm_fp8(const bf16* x, const bf16* w, int M, bf16* h_out, fp8* q, float* s, cudaStream_t st);
void k_rmsnorm_fp4(const bf16* x, const bf16* w, int M, float gin, uint8_t* q, uint8_t* sf, cudaStream_t st);
void k_quant_fp8(const bf16* x, int M, int K, fp8* q, float* s, cudaStream_t st);
void k_gemv_bf16(const bf16* x, const bf16* W, int M, int N, int K, bf16* out, cudaStream_t st);
void k_gdn_conv(const StepDev& sd, const bf16* qkvz, int ld, const bf16* convw, bf16* conv_state, bf16* pconv,
                bf16* hist, bf16* out, cudaStream_t st);  // hist: scratch [nseq][3][10240]
void k_gdn_recur(const StepDev& sd, const bf16* conv_out, const bf16* ab, const bf16* z, int ldz, const float* negA,
                 const float* dt_bias, const bf16* normw, void* state, int state_dtype, float* pend, bf16* out,
                 cudaStream_t st);
// state_dtype: 0 fp32, 1 bf16, 2 fp16
void k_attn_prep(const StepDev& sd, const bf16* qkv, const bf16* qn, const bf16* kn, bf16* q_out, void* kc, void* vc,
                 bool fp8kv, float kscale, float vscale, cudaStream_t st);
void k_attn(const StepDev& sd, const bf16* q, const bf16* qkv_gate, const bf16* kc, const bf16* vc, bf16* out,
            cudaStream_t st);
void k_silu_mul_fp4(const bf16* g, const bf16* u, int ld, int M, float gin, uint8_t* q, uint8_t* sf, cudaStream_t st);
void k_silu_mul_bf16(const bf16* g, const bf16* u, int ld, int M, int n, bf16* out, cudaStream_t st);
void k_silu_mul_fp8(const bf16* g, const bf16* u, int ld, int M, fp8* q, float* s, cudaStream_t st);
void k_gather_rows(const bf16* x, const int* rows, int n, bf16* out, cudaStream_t st);
// copy x rows into hcap[:, slot*HID ...] (capture of the residual stream for the drafter): hcap row stride = ld
void k_capture(const bf16* x, int M, bf16* hcap, int ld, int col, cudaStream_t st);
void k_argmax(const bf16* logits, int n, int* out, cudaStream_t st);

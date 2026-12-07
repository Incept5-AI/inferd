// incoai/Inkling-2-Mini-DFlash2 as the Inkling drafter's proposer (DRAFT_DF2=<draft dir>, 2026-11-29). The design is
// drafter.cu's (the 27B DFlash2): 5 Qwen3-style layers (32 q / 8 kv heads x 128, SwiGLU 6912) with dynamic grouped
// convolutions (kernel 2, groups of 16) around attention and the MLP, attending non-causally within the block of 8 and
// to K/V projected from the target's context features (sliding window 2048, a ring of 2064 rows per slot), then the
// target's head, top 16 per row and the rank-256 candidate selector (greedy walk; SPEC_Q sampled walk).
// Inkling specifics (as the Mac engine's DFlash2 path for Inkling): the context features are exactly InkModel::taps (the rows
// entering visits 5 / 23 / 41 and the final norm, fc's 9,216-wide input as is); block rows are the anchor and 7 x
// the mask id 200056, all through the target's embed + embed_norm; the head is the target's unembed over the 200,058
// real ids; the selector's softcap ("after_correction") is monotone, so a greedy walk ignores it.
// Drafter (ink_drafter.cu) keeps its depth controller, context bookkeeping and SPEC_Q plumbing; it calls this for the
// proposals. The drafter only proposes: the target verifies every token, so this never changes the output.
#pragma once
#include "ink_model.h"
#include "sampler.h"

struct DfW8 { uint8_t* q = nullptr; float* s = nullptr; };  // e4m3 weights + a scale per output row (inkk::w8_quant)
struct InkDF2 {
  static constexpr int D = 2304, HQ = 32, HKV = 8, DH = 128, I = 6912, NL = 5, KP = 576, BLK = 8, RING = 2064,
                       WINDOW = 2048, TOPK = 16, RANK = 256, MASK = 200056, QKVW = (HQ + 2 * HKV) * DH;
  using W8 = DfW8;
  struct Lyr {
    bf16 *in_ln, *post_ln, *qn, *kn, *base_attn, *base_mlp, *kp_attn, *kp_mlp, *Wqkv, *Wo, *Wgu, *Wd;
    W8 q_kpa, q_kpm, q_qkv, q_kv, q_o, q_gu, q_d;
  };
  InkModel* tgt = nullptr;
  cudaStream_t st = nullptr;
  int n_slots = 0, max_ctx = 0, max_b = 0, vocab = 0;
  float theta = 1e4f;
  bool w8 = true;
  Lyr L[NL];
  bf16 *fc = nullptr, *hidden_norm = nullptr, *norm = nullptr, *hproj = nullptr, *pred_cb = nullptr, *succ_cb = nullptr;
  W8 q_fc, q_head, q_dhead;
  // DF2_VOCAB=N (> 0): drafts score only Vd ids (the first N of DF2_VMAP's frequency ranking + the special tail >= 199990)
  // from a compacted head copy dhead [Vd][D] (+ W8); dmap[i] = its token id. 0 = the whole head (200,058 ids).
  int Vd = 0;
  bf16* dhead = nullptr;
  int* dmap = nullptr;
  bf16 *RK = nullptr, *RV = nullptr;  // [layer][slot][RING][HKV][DH]
  // scratch
  bf16 *cin = nullptr, *ch = nullptr, *cn = nullptr, *ckv = nullptr;                          // context
  bf16 *x = nullptr, *h = nullptr, *h2 = nullptr, *kp = nullptr, *qkv = nullptr, *qb = nullptr, *at = nullptr,
       *ao = nullptr, *gu = nullptr, *hh = nullptr, *xl = nullptr, *hn = nullptr, *lg = nullptr, *hp = nullptr;  // block
  int *d_rows = nullptr, *d_pos = nullptr, *d_slot = nullptr, *d_cand = nullptr, *d_draft = nullptr, *d_tok = nullptr,
      *d_bpos = nullptr, *d_bslot = nullptr, *d_lrows = nullptr, *d_spos = nullptr, *d_sslot = nullptr;
  float* d_unary = nullptr;
  int* h_stage = nullptr;
  std::map<int, cudaGraphExec_t> graphs;  // DF2_GRAPH: the draft pass's kernels per (B, sampled) key
  void forward_kernels(int B, const DraftSamp* samp, const int* qdst, int* qid, float* qp, bool prof);

  void load(const std::string& dir, InkModel& target, int max_seqs, int max_ctx_rows, int slots);
  void copy_slot(int src, int dst);
  void append_context(const int* rows, const int* pos, const int* slot, int n);  // rows of the step just run
  // B sequences: anchor token at position pos in slot; writes 7 drafts per sequence (host, synchronous) into out[j * 7 ..].
  // samp (device, B entries) / qdst / qid / qp: SPEC_Q (null = greedy walks).
  void propose(const int* anchor, const int* pos, const int* slot, int B, int* out, const DraftSamp* samp,
               const int* qdst, int* qid, float* qp);
  W8 quant(const bf16* Wt, size_t N, int K);
  void lin(const bf16* A, const bf16* Wt, void* C, bool f32out, int M, int N, int K, const W8& w = W8());
  double ring_bytes() const { return 2.0 * NL * n_slots * RING * HKV * DH * 2; }
};

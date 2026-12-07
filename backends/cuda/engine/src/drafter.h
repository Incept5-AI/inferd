// DFlash2 drafter (incoai/Qwen3.8-27B-DFlash2): 5 Qwen3-style layers with dynamic grouped convolutions around
// attention and MLP, attending (non-causally within the block, sliding window 2048) to K/V projected from the
// target's hidden states at layers 5/19/33/47/61. Shares the target's embedding and lm_head; a candidate selector
// (top-16 + predecessor/successor codebooks) walks the 7 draft positions. Linear weights are quantized to FP8
// (per-channel) at load and run on the target's FP8 GEMM path.
#pragma once
#include "model.h"
#include "sampler.h"

struct Drafter {
  int nl = 5, Hq = 32, Hkv = 8, D = 128, window = 2048, block = 8, mask_id = 248070, topk = 16, rank = 256;
  int ring = 2064;  // >= window + block; ring index = pos % ring
  int draft_vocab = 0;  // DRAFT_VOCAB (default 98304: ids below it cover 99.5%+ of real tokens)
  float theta = 1e7f, eps = 1e-6f;
  std::vector<int> target_layers;
  struct L {
    bf16 *in_norm, *post_norm, *q_norm, *k_norm, *base_attn, *base_mlp;
    Fp8W kp_attn, kp_mlp, qkv, kv, o, gate_up, down;  // kv = rows 4096.. of qkv
  };
  std::vector<L> layers;
  Fp8W fc;
  bf16 *hidden_norm = nullptr, *norm = nullptr, *hproj = nullptr, *pred_cb = nullptr, *succ_cb = nullptr;
  std::vector<bf16*> kr, vr;  // per layer [slots][ring][Hkv][D]
  Model* tgt = nullptr;
  int max_ctx = 0, max_seqs = 0;
  std::vector<int> nd;  // drafts proposed per sequence by the last draft() (empty: always block - 1)
  // Flash-Next copy drafts (copydraft.h): per sequence of the next draft(), stop the MTP chain after d1 when d1 equals
  // this token (-1: never, -2: always). Empty: no effect. Unused by the DFlash2 drafter.
  std::vector<int> stop_d1;
  // Sampled drafts (SPEC_Q, 2026-11-26): per sequence of the next draft(), the request's sampling parameters (temp 0:
  // greedy draft). Empty: every draft greedy. After draft(), q_on says whether d_qid / d_qp hold the draft distribution
  // of each drafted row (row s * (block - 1) + j; SAMPLE_QK candidates) for the sequences with temp > 0.
  std::vector<DraftSamp> samp;
  bool q_on = false;
  int* d_qid = nullptr;
  float* d_qp = nullptr;
  DraftSamp *h_samp = nullptr, *d_samp = nullptr;
  // scratch
  bf16 *cx = nullptr, *h = nullptr, *h2 = nullptr, *x = nullptr, *kp = nullptr, *qkvb = nullptr, *qb = nullptr,
       *attn = nullptr, *ao = nullptr, *gu = nullptr, *xl = nullptr, *logits = nullptr, *hp = nullptr;
  Fp8Act a8;
  int *d_rows = nullptr, *d_pos = nullptr, *d_slot = nullptr, *d_tok = nullptr, *d_bpos = nullptr, *d_bslot = nullptr,
      *d_lrows = nullptr, *d_cand = nullptr, *d_draft = nullptr;
  float* d_unary = nullptr;
  int* h_stage = nullptr;
  cudaEvent_t stage_ev = nullptr;

  void load(const std::string& dir, Model& target, int max_seqs, int max_ctx_rows);
  void copy_slot(int src, int dst);  // ring K/V of a slot (incl. snapshot slots)
  // Context: target rows (indices into the target's hcap of the step just run) entering each sequence's window.
  void append_context(const int* hcap_rows, const int* pos, const int* slot, int n);
  // Draft a block per sequence: anchor (bonus) token at position pos. Writes block-1 draft tokens per sequence into
  // out (host, after sync) — S x (block-1).
  void draft(const int* slot, const int* pos, const int* bonus, int S, int* out);
};

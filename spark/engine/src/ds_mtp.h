// DeepSeek V4.1 Flash's own drafter (DSpark: the checkpoint's mtp.0-2 blocks) for the CUDA engine, TP 1 or 2 as the
// target (the development notes, DSpark). Port of the Mac engine's working implementation (engine/src/models/dsv41/dspark.h), without its
// FP8 act_quant: Mia's EXL3 pack runs bf16 activations, as the target here does.
//
//   taps:   the mean of the 4 streams entering target layers 37, 38, 39, per row ([3][D] bf16; DsModel::forward_local).
//   ingest: each row within the last CTX positions of its sequence (end of forward_local; verify rows included, see
//           below): main_x = main_norm(main_proj(taps)); per stage s the context key rope(kv_norm_s(wkv_s(main_x)), p)
//           (theta 10,000, no YaRN) into the slot's drafter ring s at p % DR.
//   pass:   block [anchor, noise x (W-1)] at P .. P+W-1, the target's embedding in all 4 streams; 3 stages, each a
//           target-style layer (mHC, window attention over context keys P-CTX .. P-1 plus all W block keys, no causal
//           mask inside the block, sinks; MoE of 128 experts top-3 + a shared expert); head: collapse with the last FFN
//           pre, mtp.2.norm, the target's head; drafts in order: logit + Markov bias markov.head[c] . markov.embed[prev]
//           (prev = anchor, then the previous draft), argmax over the whole vocabulary, ties to the lower id.
//   TP:     heads / expert intermediate columns / head vocabulary split as the target; two fp32 all-reduces a stage;
//           per draft row one all-gather of each rank's (best value, id). Rank 1 runs the pass from a control message.
//
// Verify rows are ingested too: a rejected row sits at a position >= the next anchor, which no pass reads before the
// row is ingested again once committed (DR = 256 > CTX + any block). The drafter only proposes, so its arithmetic sets
// the acceptance rate, never the output (DsModel's verify blocks + the scheduler keep greedy output == plain).
#pragma once
#include <string>
#include <vector>

#include "ds_model.h"

struct DsMtp {
  static constexpr int NS = 3, E = 128, K = 3, CTX = 128, DR = 256, WMAX = 8, TAP0 = 37;
  DsModel& m;
  int W = 5, noise = 128799;
  struct Stage {
    bf16 *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *kv_norm = nullptr;
    float *hc_fn[2] = {}, *hc_scale[2] = {}, *hc_base[2] = {};
    X3W wq_a, wq_b, wkv, wo_a, wo_b;
    float* sink = nullptr;
    half* gate_w = nullptr;
    float* gate_b = nullptr;
    X3W e_w1, e_w3, e_w2, s_w1, s_w3, s_w2;
  } S[NS];
  X3W main_proj;
  bf16 *main_norm = nullptr, *norm2 = nullptr, *membed = nullptr;  // membed [VOC][256]
  half* mhead = nullptr;                                            // [Vl][256]: this rank's vocabulary half
  std::vector<void*> allocs;
  // state: drafter rings [NS][slots][DR][HD] (live + snapshot slots)
  bf16* dring = nullptr;
  // taps of the step (rows after the cone): [rows_cap][3][D]
  bf16* taps = nullptr;
  // scratch
  int n_ing_max = 0;
  bf16 *tapg = nullptr, *mainx = nullptr, *kvi = nullptr, *hsd = nullptr;
  float* lgt = nullptr;         // [W * max_slots][Vl] head logits (this rank's half)
  float *pbest = nullptr, *gbest = nullptr;  // per (seq, chunk) partial bests / gathered per-rank bests
  int *d_tab = nullptr, *h_tab = nullptr, *d_drafts = nullptr, *h_drafts = nullptr;
  int *psel = nullptr, *ppos = nullptr;  // MoE: [rows][3] selections, pos_of
  size_t tab_ints = 0;
  // stats (rank 0)
  long n_pass = 0;
  double t_pass = 0, t_ingest = 0;
  // DS_MTP_DUMP=<file> (ds_mtp_check): per pass the inputs and outputs for tools/ds_mtp_ref.py
  FILE* dump = nullptr;
  std::vector<int> dump_ing_pos;  // positions ingested by the last forward (host copy of their taps in dump_ing_taps)
  std::vector<uint16_t> dump_ing_taps;
  bool keep_ing = false;

  explicit DsMtp(DsModel& m_) : m(m_) {}
  void load(const std::string& dir);
  void tap(int k, const bf16* hs, int M);  // forward_local, before target layer TAP0 + k
  void ingest();                           // forward_local, after the last layer (rows / sequences of the step)
  void copy_slot(int src, int dst);
  // Rank 0: drafts for S sequences (slot, anchor at position P) -> out [S][W] (host). Mirrors the pass to rank 1.
  void draft(const int* slot, const int* pos, const int* anchor, int S, int* out);
  void draft_local(const std::vector<int>& payload);  // both ranks: payload = S, slots[S], pos[S], anchors[S]
  void lin64(const void* x, int ldx, int M, const X3W& w, void* out, bool of32, int ldo);  // <= 64-row passes
};

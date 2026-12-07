// Inkling 2 Mini's DSpark drafter (the checkpoint's mtp.safetensors) for the scheduler (ink_inferd): the interface of
// drafter.h's Drafter. Port of the Mac engine's working implementation (// engine/src/models/inkling/dspark.h + kernels/model/inkling_dspark.metal; reference oMLX 0.8.2). Study log: the development notes.
//
//   context: every committed target row -> 4 mixtures of the target's taps (InkModel::taps: the residual entering layer
//            visits 5 / 23 / 41 and the final norm output), m_i = rms_norm(sum_j softmax(fuse_weight)[i][j] tap_j);
//            draft layer i < 3: k = rope(k_norm_ctx(k_proj_ctx(m_i))), v = v_proj_ctx(m_i) into the slot's ring at
//            pos % cap with a position tag; m_3 into the slot's Markov ring.
//   block:   [anchor, mask x 7] at positions P .. P+7; 3 pre-norm layers (q/k head norms, RoPE theta 1e6, GQA 24/8 x
//            128, SiLU MLP 9216); every block row attends the context positions [P - 1023, P) and all 8 block rows.
//   propose: base = unembed(norm(h)) of the mask rows; the Markov RNN head walks left to right from the anchor and
//            adds fold = unembed @ hidden_out (folded at load) x latent to the base logits; argmax.
// The drafter only proposes: the target verifies every token (InkModel verify blocks), so its arithmetic decides the
// acceptance rate, never the output.
#pragma once
#include "ink_model.h"
#include "sampler.h"

// Cost-priced depth per request (the Mac lane's InkDepth): k in [0, K] maximising E(k) / T(k), E = expected tokens of a
// round with k drafts (per-position acceptance, pooled prior), T = the measured round time with k drafts.
struct InkCost { double t[8] = {}, tn[8] = {}; };
struct InkDepth {
  static constexpr int KM = 7;
  double hit[KM + 1] = {}, tot[KM + 1] = {};
  InkCost* cost = nullptr;
  int zero_run = 0, probe_every = 8, nround = 0;
  double ph = 0, pt = 0;
  double rate(int j) const {
    const double a = (ph + 1) / (pt + 2);
    return (hit[j] + 8 * a) / (tot[j] + 8);
  }
  double tmodel(int k) const;
  int choose(int K);
  void update(int k, int a, double sec, bool first = true);
};

struct DsW8 { uint8_t* q = nullptr; float* s = nullptr; };
struct InkDF2;  // ink_dflash2.h: DRAFT_DF2=<dir> proposes with incoai/Inkling-2-Mini-DFlash2 instead of DSpark

struct Drafter {
  int block = 8, max_ctx = 2048;
  InkDF2* df2 = nullptr;  // DRAFT_DF2 (2026-11-29): the DFlash2 draft model; null = the checkpoint's DSpark head
  std::vector<int> nd;  // drafts proposed per sequence by the last draft()
  void load(const std::string& dir, InkModel& target, int max_seqs, int max_ctx_rows);
  void copy_slot(int src, int dst);  // rings, tags and Markov ring of a slot (incl. snapshot slots)
  // Context: committed target rows (indices into the step just run) with their positions and slots.
  void append_context(const int* rows, const int* pos, const int* slot, int n);
  // Draft per sequence: anchor (bonus) token at position pos. Writes nd[i] <= block - 1 tokens per sequence into
  // out (host, synchronous): S x (block - 1).
  void draft(const int* slot, const int* pos, const int* bonus, int S, int* out);
  // Sampled drafts (SPEC_Q, 2026-11-26, as drafter.h): per sequence of the next draft(), the request's sampling
  // parameters (temp 0: greedy draft). Empty: every draft greedy (the old k_pick path, unchanged). After draft(), q_on
  // says whether d_qid / d_qp hold the draft distribution of each drafted row (row i * (block - 1) + j, SAMPLE_QK
  // candidates) for the sequences with temp > 0.
  std::vector<DraftSamp> samp;
  bool q_on = false;
  int* d_qid = nullptr;
  float* d_qp = nullptr;
  DraftSamp *h_samp = nullptr, *d_samp = nullptr;  // per active sequence of the step (max_b)
  int *h_qdst = nullptr, *d_qdst = nullptr;         // its first q row (i * (block - 1))

  // ---- internals
  static constexpr int NL = 3, W = 8, H = 24, HKV = 8, DH = 128, I = 9216, RANK = 256, WINC = 1023;
  static constexpr int CAP = (WINC + W + 7) / 8 * 8;  // ring rows per slot (1032)
  InkModel* tgt = nullptr;
  cudaStream_t st = nullptr;
  int max_b = 0, n_slots = 0;
  struct Lyr { bf16 *in_ln, *post_ln, *mixw, *qn, *kn, *Wqkv, *Wkvc, *Wo, *Wgu, *Wd; };
  Lyr Ls[NL];
  bf16 *kn_ctx = nullptr, *norm = nullptr, *mask = nullptr, *mk_norm = nullptr, *w1 = nullptr, *rnn_w = nullptr,
       *rnn_b = nullptr, *fold = nullptr;
  float *alpha = nullptr, *fbias = nullptr;
  bf16 *RK = nullptr, *RV = nullptr, *mkr = nullptr;  // [slot][NL][HKV][CAP][DH], [slot][CAP][D]
  int* tag = nullptr;                                 // [slot][CAP]
  bf16 *mix = nullptr, *kvc = nullptr;
  int *d_rows = nullptr, *d_pos = nullptr, *d_slot = nullptr, *d_anchor = nullptr, *d_bpos = nullptr, *d_bslot = nullptr,
      *d_prev = nullptr, *d_drafts = nullptr;
  float *h = nullptr, *y = nullptr, *Q = nullptr, *base = nullptr, *mkp = nullptr, *mklog = nullptr;
  bf16 *x = nullptr, *qkv = nullptr, *BK = nullptr, *ob = nullptr, *gu = nullptr, *hh = nullptr, *dh = nullptr,
       *mkin = nullptr, *state = nullptr, *latent = nullptr;
  // depth control
  bool adapt = true;
  int fixed_k = 7;
  InkCost cost[65];  // round times by depth, per number of decoding sequences in the step (the step is shared)
  // One depth per step, chosen per load: pool[S] holds the acceptance rates and round times seen with S decoding
  // sequences (the step and its expert sweep are shared, so a depth is a joint decision), and probes depth 0 every
  // 32nd step so "no drafts" is always a measured alternative.
  InkDepth pool[65];
  long pool_steps[65] = {};
  double last_draft_t = 0;
  struct SlotCtl { InkDepth d; int last_pos = -1, last_k = 0, last_S = 1; double last_t = 0; };
  std::vector<SlotCtl> ctl;
  long n_rounds = 0, n_drafted = 0, n_accepted = 0;  // since load (for the log)
  // DRAFT_W8 (1): the drafter's linears, its head read and the Markov fold as e4m3 + a scale per output row (half the
  // bytes of a draft). The drafter only proposes, so this moves the acceptance rate, never the output.
  using W8 = DsW8;
  bool dw8 = true;
  W8 q_qkv[NL], q_o[NL], q_gu[NL], q_d[NL], q_head, q_fold, q_rnn;
  W8 quant(const bf16* Wt, size_t N, int K);
  void lin(const bf16* A, const bf16* Wt, void* C, bool f32out, int M, int N, int K, const W8& w8 = W8());
};

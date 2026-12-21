// Muse Glimmer 1.5 (gl_inferd): Meta's DFlash2 assistant as the scheduler's Drafter (lane glimspark P2, 20 Dec 2026).
// meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant: 5 Qwen3-style layers (32 q / 8 kv heads x 128, SwiGLU 19968) with
// dynamic grouped convolutions (kernel 2, groups of 16) around attention and the MLP, attending non-causally within
// the block of 16 and to K/V projected from the target's context features (the residual after target layers
// 1 / 13 / 25 / 37 / 49: fc's 5 x 6656 input; sliding window 2048, a ring of WINDOW + BLK rows per slot), then the
// target's lm_head (raw: no output multiplier, no softcap, as the Mac engine's spec/dflash2.h), top 16 per row and the
// rank-256 candidate selector (greedy walk). The design is ink_dflash2.cu's (itself drafter.cu's, the 27B DFlash2)
// with Glimmer's dimensions; block rows embed through the target's NVFP4 table without embed_norm (as the Mac drafter
// does). Linears: the checkpoint's NVFP4 (W4A16) through exact_fp4; kernel projections and the selector bf16.
// The drafter only proposes: the target verifies every token, so this never changes the output.
// Depth: fixed (DRAFT_K, default 15 = the whole block); no drafts above DRAFT_SEQS decoding sequences (64).
#pragma once
#include <string>
#include <vector>

#include "gl_model.h"
#include "sampler.h"

struct GlDF2 {
  static constexpr int D = gl::D, HQ = 32, HKV = 8, DH = 128, I = 19968, NL = 5, KP = 4 * (D / 16), BLK = 16;
  static constexpr int WINDOW = 2048, RING = WINDOW + BLK, TOPK = 16, RANK = 256, QKVW = (HQ + 2 * HKV) * DH;
  static constexpr int NCTX = gl::NTAP * D;
  struct Lyr {
    bf16 *in_ln, *post_ln, *qn, *kn, *base_attn, *base_mlp, *kp_attn, *kp_mlp;
    Fp4W qkv, kv, o, gu, d;
  };
  GlModel* tgt = nullptr;
  cudaStream_t st = nullptr;
  int n_slots = 0, max_ctx = 0, max_b = 0, mask = 0;
  float theta = 500000.f, eps = 1e-5f;
  Lyr L[NL];
  Fp4W fc, head;  // head: the target's lm_head without the output multiplier
  bf16 *hidden_norm = nullptr, *norm = nullptr, *hproj = nullptr, *pred_cb = nullptr, *succ_cb = nullptr;
  bf16 *RK = nullptr, *RV = nullptr;  // [layer][slot][RING][HKV][DH]
  bf16 *cin = nullptr, *ch = nullptr, *cn = nullptr, *ckv = nullptr;
  bf16 *x = nullptr, *h = nullptr, *h2 = nullptr, *kp = nullptr, *qkv = nullptr, *qb = nullptr, *at = nullptr, *ao = nullptr,
       *gu = nullptr, *hh = nullptr, *hn = nullptr, *lg = nullptr, *hp = nullptr;
  int *d_rows = nullptr, *d_pos = nullptr, *d_slot = nullptr, *d_cand = nullptr, *d_draft = nullptr, *d_tok = nullptr,
      *d_bpos = nullptr, *d_bslot = nullptr, *d_lrows = nullptr, *d_spos = nullptr, *d_sslot = nullptr;
  float* d_unary = nullptr;
  DraftSamp* d_samp = nullptr;
  int* h_stage = nullptr;
  void load(const std::string& dir, GlModel& target, int max_seqs, int max_ctx_rows, int slots);
  void copy_slot(int src, int dst);
  void append_context(const int* rows, const int* pos, const int* slot, int n);
  void propose(const int* anchor, const int* pos, const int* slot, int B, int* out, const DraftSamp* samp = nullptr,
               const int* nmax = nullptr, int* tout = nullptr);  // out: B x (BLK - 1); tree mode (nmax, tout): B x [1 + 2 TMAXN]
  static constexpr int TMAXN = 64;
  int tree_children = 4;
  float tree_tau = 1.f, tree_tau_s = 1.6f;
  float cpl_mult = 1.f, cpl_cap = 0.f, cpl_noise = 1.f;  // coupled drafts' logit mapping (GL_CPL_*)
  int kc = 64;                                           // selector candidates a depth (GL_DF2_TOPK)
  int attn_nz = 6;                                       // drafter attention key splits (GL_DF2_ATTN_SPLIT)
  float* apart = nullptr;
  bool trim = true;                                      // GL_DF2_TRIM: head rows only to the deepest tree's depth
  int *d_nmax = nullptr, *d_tree = nullptr;
};

struct Drafter {
  int block = GlDF2::BLK, max_ctx = 2048;
  std::vector<int> nd;
  std::vector<DraftSamp> samp;
  bool q_on = false;     // no q tables: SPEC_Q's min(1, p / q) verify is not used
  bool coupled = true;   // GL_COUPLED (default 1): sampled requests get coupled Gumbel drafts, verified by plain sampling
  // token trees (GL_TREE nodes besides the root, 0 = chains): per decoder i of the last draft(): tcount[i] nodes (node 0 =
  // the root, the bonus token), ttok / tpar [i][TMAXN] tokens and parent nodes
  int tree_nodes = 0, tree_rows = 32, tree_min = 1, tree_cap = 256;  // tree_cap: the target's tree rows a step
  std::vector<int> tcount, ttok, tpar;
  int* d_qid = nullptr;
  float* d_qp = nullptr;
  long n_rounds = 0, n_drafted = 0, n_accepted = 0;
  GlDF2 df2;
  int fixed_k = GlDF2::BLK - 1, max_seqs_draft = 64;
  struct SlotCtl { int last_pos = -1, last_k = 0; };
  std::vector<SlotCtl> ctl;
  void load(const std::string& dir, GlModel& target, int max_seqs, int max_ctx_rows);
  void copy_slot(int src, int dst) { df2.copy_slot(src, dst); }
  void append_context(const int* rows, const int* pos, const int* slot, int n) { df2.append_context(rows, pos, slot, n); }
  void draft(const int* slot, const int* pos, const int* bonus, int S, int* out);
};

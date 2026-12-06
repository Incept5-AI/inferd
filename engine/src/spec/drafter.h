// Drafters behind one interface (refactor P13; 01-model-runtime.md §3.2, PLAN.md P13).
//
// - TargetTaps: what a drafter may use of its target (implemented by the target model, Qwen35 today): the shared
//   embedding and lm_head, the hidden capture at the drafter's target layers, the step's logits / token / tree rows,
//   and the target's linear route table, norm and weight layout. A drafter never names the target's class.
// - Drafter (plain C++ since P15: src/core/drafter.h): what the runtime (scheduler, server, SSD tier) knows of a
//   drafter. Its policy traits replace the old "is it DFlash2 or MTP" tests; the drafter-specific planning (DFlash2's
//   trees, fill rows and block scratch, MTP's folds and copy-chain check) goes through the typed views as_block() /
//   as_mtp().
// - Every verify-row size comes from core::SpecSizing (src/core/spec.h).
#pragma once
#include <vector>
#include "../core/consts.h"
#include "../core/drafter.h"
#include "../core/spec.h"
#include "../backend/metal/gpu.h"
#include "../weights.h"

namespace spec {

// The rows of the target's GPU token-tree inputs (TREE_GPU): positions, parent, depth and ancestor tables.
struct TreeRows { BufRef rpos, tpar, tdep, tanc; };

struct TargetTaps {
  virtual ~TargetTaps() = default;
  // Shared weights. The embedding comes in every precision: a drafter must pick embed4/8/16 by its bits (a 4-bit
  // lookup on an 8-bit table dropped acceptance to 1.1 tokens/cycle). Both are read at the time of the call (the
  // target flips its lm_head after the drafter is built).
  virtual const QLinear& embedding() const = 0;
  virtual const QLinear& head() const = 0;
  // [max_tokens, capture layers x hidden]: the target's residual at the layers enable_spec was given, per step row.
  virtual BufRef captured() const = 0;
  virtual BufRef logits() const = 0;         // the step's logits (a drafter may score drafts there before verify)
  virtual BufRef verify_tokens() const = 0;  // the step's token rows: drafts go into a sequence's verify rows
  // Targets whose rows carry ids hashed from their tokens (Qwen4's n-gram embedding): recompute them for the verify rows
  // a drafter filled on the GPU. h2[b] = the two tokens before step sequence b's first row; maxn = the longest sequence.
  virtual void fix_draft_ids(Enc& e, const std::vector<std::array<int, 2>>& h2, int maxn) { (void)e, (void)h2, (void)maxn; }
  virtual TreeRows tree_rows() const = 0;
  // The target's ops: its linear route table (W4A8 / QA8 / qmv / MLX qmm ...), its RMS norm, its weight layout for
  // linears it will run (flipped for W4A8: a drafter's linears must be prepared like the target's), and scratch for
  // linears wider than its own (the DFlash2 fc's K = 5 x hidden).
  virtual void linear(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) = 0;
  virtual void norm(Enc& e, const BufRef& in, const BufRef& w, const BufRef& out, int rows, int D) = 0;
  virtual void prepare_linears(const std::vector<QLinear*>& ws) = 0;
  virtual void reserve_scratch(int K) = 0;
};

}  // namespace spec

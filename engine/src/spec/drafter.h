// Drafters behind one interface (refactor P13; 01-model-runtime.md §3.2, PLAN.md P13).
//
// - TargetTaps: what a drafter may use of its target (implemented by the target model, Qwen35 today): the shared
//   embedding and lm_head, the hidden capture at the drafter's target layers, the step's logits / token / tree rows,
//   and the target's linear route table, norm and weight layout. A drafter never names the target's class.
// - Drafter: what the runtime (scheduler, server, SSD tier) knows of a drafter. Its policy traits replace the old
//   "is it DFlash2 or MTP" tests; the drafter-specific planning (DFlash2's trees, fill rows and block scratch, MTP's
//   folds and copy-chain check) goes through the typed views as_dflash2() / as_mtp().
// - Every verify-row size comes from core::SpecSizing (src/core/spec.h).
#pragma once
#include <vector>
#include "../core/consts.h"
#include "../core/spec.h"
#include "../gpu.h"
#include "../weights.h"

struct DFlash2;
struct MtpDrafter;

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
  virtual TreeRows tree_rows() const = 0;
  // The target's ops: its linear route table (W4A8 / QA8 / qmv / MLX qmm ...), its RMS norm, its weight layout for
  // linears it will run (flipped for W4A8: a drafter's linears must be prepared like the target's), and scratch for
  // linears wider than its own (the DFlash2 fc's K = 5 x hidden).
  virtual void linear(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) = 0;
  virtual void norm(Enc& e, const BufRef& in, const BufRef& w, const BufRef& out, int rows, int D) = 0;
  virtual void prepare_linears(const std::vector<QLinear*>& ws) = 0;
  virtual void reserve_scratch(int K) = 0;
};

// A row of the target's step whose hidden capture enters a drafter's context ring.
struct CtxRow { int hcap_row, pos, slot; };

struct Drafter : core::DrafterSlots {
  virtual const char* name() const = 0;
  // The widest block the policy may use (verify rows per sequence: staged token + drafts).
  virtual int max_block() const = 0;
  // Autoregressive drafters (MTP) run one target-architecture layer pass per draft; block drafters (DFlash2) one pass.
  virtual bool autoregressive() const = 0;
  // Target layers whose hidden rows the drafter reads (TargetTaps::captured); empty: none.
  virtual const std::vector<int>& capture_layers() const = 0;
  // The block the target's verify outputs are sized for (Model::enable_spec): max_block() unless the drafter's
  // sequences can verify longer chains (MTP with context-copy chains: kMaxBlock).
  virtual int verify_block() const { return max_block(); }
  // Its per-slot state follows the target's slot copies and resets (prefix snapshots, restores, new sequences).
  virtual void encode_zero_slot(id<MTLBlitCommandEncoder> b, int s) { (void)b, (void)s; }
  virtual void encode_copy_slot(id<MTLBlitCommandEncoder> b, int src, int dst) { (void)b, (void)src, (void)dst; }
  // The drafter-specific views (nullptr when it is the other kind).
  virtual DFlash2* as_dflash2() { return nullptr; }
  virtual MtpDrafter* as_mtp() { return nullptr; }
};

}  // namespace spec

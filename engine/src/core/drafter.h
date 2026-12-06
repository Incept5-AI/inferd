// Drafters as the runtime sees them (refactor P13 / P15; 01-model-runtime.md §3.2). Plain C++: the scheduler, the
// server's policy and the SSD tier use these; the implementations (DFlash2: src/spec/dflash2.h, the MTP head:
// src/models/qwen4/mtp.h) record their GPU work into the step's ops::StepRecorder. What a drafter may use of its
// target (TargetTaps) is backend code: src/spec/drafter.h.
//
// - Drafter: the policy traits every drafter has, and its per-slot state (snapshots, restores, resets, the SSD tier).
// - BlockDrafter: a drafter that drafts a block per sequence in one pass (DFlash2): context appends, blocks, GPU token
//   trees, and the host views of its candidates for host-built trees.
// - MtpDrafter (src/core/mtp.h): an autoregressive head (Flash-Next's MTP).
#pragma once
#include <array>
#include <vector>
#include "consts.h"
#include "spec.h"
#include "tree.h"

namespace ops { struct StepRecorder; }

namespace spec {

struct BlockDrafter;
}
struct MtpDrafter;

namespace spec {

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
  virtual void zero_slot(ops::StepRecorder& r, int s) { (void)r, (void)s; }
  virtual void copy_slot(ops::StepRecorder& r, int src, int dst) { (void)r, (void)src, (void)dst; }
  // true: the drafter's per-slot state is rebuilt by the step that prefills a resumed prompt's uncached tail, and its
  // own KV lives in the target's paged pools, so a stateless target may still resume at any trie node with it loaded
  // (GLM-5.3's MTP layer). false: resumes need slot snapshots (DFlash2 rings, Flash-Next's PLE state).
  virtual bool stateless_resume() const { return false; }
  // The drafter-specific views (nullptr when it is the other kind).
  virtual BlockDrafter* as_block() { return nullptr; }
  virtual MtpDrafter* as_mtp() { return nullptr; }
};

// A block per speculative sequence: (slot, position of the staged token, staged token, row of the staged token in the
// target's verify batch). The drafter writes the draft tokens into the target's verify rows after it.
// tree: the caller builds the verify rows (tree.h). vlen: verify rows the sequence takes (0 = the block): a decode that
// lands on a snapshot boundary verifies fewer rows than the drafter drafts, and draft_select fills only those.
// len: rows drafted for the sequence (0 = L). Lengths may differ within a step (the scheduler's SPEC_FILL): every
// kernel takes a sequence's rows from its start / length, so each sequence drafts as in a uniform block of its own
// length; the attention instance, its splits and the segment test are those of the longest block.
struct BlockSeq { int slot, pos, staged, vrow; bool tree = false; int vlen = 0; int len = 0; };

struct BlockDrafter : Drafter {
  int block = 0;     // the widest block (DRAFT_BLOCK)
  int max_rows = 0;  // block rows the scratch holds: sizing.rows when set (the scheduler's cap), else max_seqs x kMaxBlock
  // Context append: rows of the target's hidden capture to enter into each sequence's ring (up to max_tokens rows).
  // `set` picks one of two input-buffer sets so two appends can share a step.
  virtual void encode_context(ops::StepRecorder& r, const std::vector<CtxRow>& rows, int set = 0) = 0;
  virtual void encode_block(ops::StepRecorder& r, const std::vector<BlockSeq>& seqs, int L = 0) = 0;
  // After encode_block, in the same pass: ids the target derives from row tokens (Qwen4's n-gram ids) for the rows
  // just drafted. h2[b] = the two tokens before step sequence b's first row; maxn = the step's longest sequence.
  virtual void fix_ids(ops::StepRecorder& r, const std::vector<std::array<int, 2>>& h2, int maxn) { (void)r, (void)h2, (void)maxn; }
  // Token trees built on the GPU (TREE_GPU=1) from this cycle's block, straight into the target's verify rows:
  // seqs[i] = {drafter row of its block, target row of its root, pos0, rows}.
  virtual void encode_tree(ops::StepRecorder& r, const std::vector<std::array<int, 4>>& seqs, const TreeParams& tp,
                           int L) = 0;
  // Host views of the drafted candidates of the block at drafter row `row0` (host-built trees, after a host point).
  virtual DraftOut draft_out(int row0, int L) const = 0;
  BlockDrafter* as_block() override { return this; }
};

}  // namespace spec

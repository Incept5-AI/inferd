// What the runtime (scheduler, spill tier, server) knows about a loaded model and the GPU it runs on (refactor P10;
// 01-model-runtime.md §2.3 and §7.2, PLAN.md §2), and the model interface itself (Model; P15: a step records into an
// ops::StepRecorder, src/core/backend.h). Plain C++: no Metal or backend headers.
#pragma once
#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>
#include "cache.h"
#include "step.h"

struct Tree;  // src/core/tree.h
namespace ops { struct StepRecorder; }
namespace spec { struct TargetTaps; }

namespace core {

// The model, as the runtime sees it. Filled once the weights are loaded.
struct ModelInfo {
  std::string family;  // "qwen35" (Qwen3.5/3.6/3.8 and Qwen3), "qwen4" (Flash-Next), "gemma4", "glimmer"
  int vocab = 0, hidden = 0;
  bool moe = false;      // routed experts (the spec block policy: shorter blocks, no trees by default)
  // Contexts past `exact_ctx` tokens are not exact (Flash-Next with QSA=0: dense attention only to 2,048 tokens without
  // the sparse indexer; FN_ALLOW_LONG=1 runs it anyway). false: no such limit.
  bool exact_ctx_limited = false;
  bool spill = true;     // the SSD tier may hold this model's caches (proven restored-turn identical)
  // Cache precision options: part of the SSD tier's manifest (the knobs that change what a cache byte means).
  bool kv8 = false, kv4 = false, state_bf16 = false;
  int kv4_rot = 0;
  bool row_inv = false;  // ROW_INV: decode / verify rows of steps <= its row cap compute what they compute alone
};

// What the model can do for speculative verify, and how its verify scratch was sized (Model::enable_spec).
struct SpecCaps {
  bool trees = false;    // token-tree verify (Qwen35's GDN tree kernels; dense and MoE Qwen, not Flash-Next)
  int max_out = 0;       // output (logits) rows a step may have: verify rows + one per other sequence
  int tape_rows = 0;     // rows the recurrent rollback tapes hold: verify blocks go first in a step when < max_tokens
  int spec_rows = 0;     // verify rows the scratch was sized for (core::SpecSizing, or max_seqs x kMaxBlock)
  int vtop_k = 64;       // verify rows' candidates for exact speculative sampling (16 or 64)
  size_t tape_bytes = 0;  // bytes of the recurrent rollback tapes (the server's drafter memory line)
};

// The model's step capacity: rows and sequences per step, state slots, the KV block pool and a block-table row.
struct Capacity {
  int max_tokens = 0, max_seqs = 0, n_slots = 0, n_blocks = 0, max_blocks = 0;
};

// The GEMM row tiling the backend chose for the loaded model's linears (the route table from P12 on): how many rows a
// step of T rows really computes, so the spec policy can spend padded rows as verify rows (SPEC_FILL).
struct RowTiling {
  virtual ~RowTiling() = default;
  virtual int fill_rows(int T) const = 0;
};

// GPU facts the scheduler's spec policy may use (01 §7.2): never read from the model's GEMM members directly.
struct DeviceCaps {
  int cores = 0;
  bool tensor_units = false;  // GPU neural accelerators (Metal NAX, M5 and later)
  // Without tensor units: the 8-row tile engine for the linears (SG_TILES), the 8-row block policy (SG_POLICY).
  bool sg_tiles = false;
  // Int8-activation tile GEMMs (W4A8): steps of rows < w4a8_max run 32-row tiles (16 at <= 16 rows).
  bool w4a8 = false;
  int w4a8_max = 0;
  const RowTiling* tiling = nullptr;
  int fill_rows(int T) const { return tiling ? tiling->fill_rows(T) : T; }
};

// What the SSD tier needs of a model: the cache options and layout, and the bytes of a block's / a slot's regions in
// the spill file's order (core::CacheLayout::walk_block / walk_slot). f(ptr, bytes).
using RegionFn = std::function<void(char*, size_t)>;
struct CacheView {
  virtual ~CacheView() = default;
  virtual ModelInfo info() const = 0;
  virtual const CacheLayout& layout() const = 0;
  virtual void block_regions(int b, const RegionFn& f) = 0;
  virtual void slot_regions(int s, const RegionFn& f) = 0;
};

}  // namespace core

// The step policy a model exposes to the scheduler (command-buffer splitting, the Neural Engine split).
struct StepHooks {
  virtual ~StepHooks() = default;
  // Layers per submission (0 = one). The scheduler turns it off for host-built tree steps.
  virtual int split() const = 0;
  virtual void set_split(int layers) = 0;
  // This step runs as one submission (Flash-Next prompt steps).
  virtual void set_no_split(bool) = 0;
  // Rows of the Neural Engine split a step of T rows takes (0 = none). Such a step runs while it is recorded, so
  // anything the host writes into its inputs must be in place before encode_step.
  virtual int ane_rows(int T) const = 0;
};

// The model interface the runtime drives (refactor P10 / P15; 01-model-runtime.md §2.3, PLAN.md §2 "Model call"). The
// scheduler, the SSD tier and the server hold a Model&; Qwen35 (src/qwen35.h) implements it. A step: set_batch(StepHost)
// plans and uploads it, encode_step records it into the step's recorder, result() reads it back after the wait.
struct Model : core::CacheView {
  virtual core::DeviceCaps caps() const = 0;
  virtual core::Capacity capacity() const = 0;
  virtual size_t slot_bytes() const = 0;  // state bytes of one slot (layout().slot_bytes())
  // (Re)allocate the paged KV pool for n blocks (the server sizes it from what the rest leaves of the GPU budget).
  virtual void alloc_kv(int n_blocks) = 0;
  // Elastic KV (ELASTIC_KV, issue #24): the paged pool as a fixed virtual space of n_blocks blocks with no physical pages;
  // kv_extent(e, on) maps / unmaps the pages of blocks [e * extent_blocks, (e + 1) * extent_blocks) in every paged cache.
  // Indexing (kv_ns) is that of an n_blocks pool, so kernels and outputs are unchanged. Returns "" or why it cannot.
  virtual std::string alloc_kv_elastic(int /*n_blocks*/, int /*extent_blocks*/, int /*page_kb*/) { return "not supported by this model"; }
  virtual bool kv_extent(int /*e*/, bool /*on*/) { return false; }
  virtual size_t kv_extent_bytes() const { return 0; }  // physical bytes of one extent
  // Slot state (prefix snapshots, restores, resets) and paged blocks (snapshots that do not end on a block: a private
  // copy of the partial block), recorded into the step.
  virtual void copy_slot(ops::StepRecorder& r, int src, int dst) = 0;
  virtual void zero_slot(ops::StepRecorder& r, int s) = 0;
  virtual void copy_page(ops::StepRecorder& r, int src_block, int dst_block) = 0;

  // Speculative verify: size the verify scratch (logits for every verify row, hidden captures at `layers`, rollback
  // tapes) for blocks of `block` rows; rows > 0 caps the verify rows of a step (core::SpecSizing). A second call
  // is a no-op. set_verify(true) turns verify on (argmax for every output row, accept, rollback).
  virtual void enable_spec(const std::vector<int>& layers, int block, int rows = 0) = 0;
  // Undo enable_spec (DRAFT_KV_CTX, lane pf082m: a start that drops its drafter before the KV pool is sized): the
  // model forgets the capture layers and the tapes, so its steps are those of a start with no drafter. false: unsupported.
  virtual bool disable_spec() { return false; }
  virtual void set_verify(bool on) = 0;
  virtual core::SpecCaps spec_caps() const = 0;
  // The pick ring (refactor X1; core::StepHost::pick / seq_feed): allocate it (after enable_spec, which sizes the
  // output rows). false: the model has none, and steps must leave pick at -1 and seq_feed empty of feeds.
  virtual bool enable_picks() { return false; }
  // Lookahead (refactor X1 stage 3; core::StepHost::stage / blind), a per-model capability on top of the pick ring:
  // steps of one-row sequences may be recorded and submitted while the previous step runs, with fed tokens the host has
  // not seen. false: the model (or this build of it) cannot, and the scheduler waits for every step before the next.
  virtual bool enable_lookahead() { return false; }
  // A ring entry's picks ([output row], host-readable once the step that wrote it has completed); nullptr: no ring.
  virtual const int* picks(int entry) const { (void)entry; return nullptr; }

  // One step: plan and upload h (returns its token rows T), install host-built token trees for verify sequence b,
  // record the forward pass (and the verify head), then read the outputs once the step has completed.
  virtual int set_batch(const core::StepHost& h) = 0;
  virtual void set_tree(int b, int pos0, const Tree& t) = 0;
  // Block drafters (DFlash2) write their drafts into the verify rows on the GPU, after set_batch: the model redoes here,
  // in the same recorder, whatever its host side derived from the placeholder tokens (Qwen4: the PLE n-gram ids).
  // h2[b] = {token at pos0 - 1, token at pos0 - 2} of step sequence b; maxn = the most rows of a sequence in the step.
  virtual void drafts_written(ops::StepRecorder& r, const std::vector<std::array<int, 2>>& h2, int maxn) {
    (void)r, (void)h2, (void)maxn;
  }
  // false: a block drafter's verify rows cannot be computed from GPU-written drafts here (Qwen4 with PLE_SSD)
  virtual bool block_drafts_ok() const { return true; }
  // After the MTP head wrote its drafts into the verify rows (host-side inputs that only the drafts determine).
  virtual void mtp_drafts_written(ops::StepRecorder& r) { (void)r; }
  virtual void encode_step(ops::StepRecorder& r, int T, int S) = 0;
  virtual core::StepResult result(int T, int S) const = 0;
  virtual StepHooks& hooks() = 0;
  // Mid-step snapshot (MID_SNAP, q27-single session 7, IDEAS #78): a lone prefill chunk of T rows may run past its
  // snapshot point when mid_snap_ok(T); set_mid_snap(src, row, dst), after set_batch, arms the next encode_step to
  // also write slot src's recurrent state after `row` of the chunk's rows into slot dst. Without it the prompt-end
  // snapshot ends a step and the last 16-47 prompt rows pay a step of their own (M5 Pro 27B: ~195 ms per request).
  virtual bool mid_snap_ok(int /*T*/) const { return false; }
  virtual void set_mid_snap(int /*src*/, int /*row*/, int /*dst*/) {}
  // MID_SNAP=2 (midsnap lane, 28 Nov; contract agreed with the CUDA side): any step, lone or mixed (beside decoders and
  // other prefills). Per sequence at most one point: seq = the sequence's index in the step's StepHost order (backends
  // may reorder internally), row = rows of that sequence's chunk before the point, counted from its first row (its
  // ctx0), the chunk a prefill (spec 0), dst = the state slot to write. The backend writes every per-slot recurrent
  // state at the point into dst (GDN ssm state in its storage precision, conv tail, model extras such as Flash-Next's
  // PLE history); KV needs nothing (the point is block-aligned and the blocks before it are entered into the trie). A
  // backend whose MTP or other KV is NOT addressed through the sequence's block table must copy it too. Ordering: every
  // mid-step write happens inside the step's encode, after its block table is in place (set_batch / StepDev::fill).
  // mid_snap_ok(T, rows, row): may the next step hold such a point (T = the step's rows so far, a lower bound: the
  // backend must also accept any larger T up to the step cap; rows = the sequence's chunk; row = the point). Called at
  // planning; set_mid_snaps after set_batch arms the next encode_step (n == 0 disarms).
  struct MidSnap { int seq, row, dst; };
  virtual bool mid_snap_ok(int /*T*/, int /*rows*/, int /*row*/) const { return false; }
  virtual void set_mid_snaps(const MidSnap* /*v*/, int /*n*/) {}
  // Replay snapshot (SNAP_CAPTURE, q27-gap 25 Nov): after set_batch, arm the next encode_step's GDN replay to also write
  // verify sequence b's recurrent state after its first k committed rows into slot dst (written only when the GPU
  // commits at least k rows; the caller checks the commit). Chains, and token trees along the accepted path.
  virtual bool replay_snap_ok() const { return false; }
  virtual void set_replay_snap(int /*b*/, int /*k*/, int /*dst*/) {}
  // SNAP_CAPTURE_CHECK: byte-compare the recurrent state of slots a and b (0 equal, 1 different, -1 unsupported).
  virtual int slot_compare(int /*a*/, int /*b*/) const { return -1; }
  // What a drafter may use of this model (src/spec/drafter.h); nullptr: no drafter can attach (refactor P13).
  virtual spec::TargetTaps* taps() { return nullptr; }

  template <class M> M* as() { return dynamic_cast<M*>(this); }
};

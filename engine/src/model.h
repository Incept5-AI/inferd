// The model interface the runtime drives (refactor P10; 01-model-runtime.md §2.3, PLAN.md §2 "Model call"). The
// scheduler, the SSD tier and the server hold a Model&; Qwen35 (src/qwen35.h) implements it. A step is still the
// two-phase Metal form: set_batch(StepHost) plans and uploads it, encode_step encodes it into the caller's command
// buffer, result() reads it back. Model::forward(StepHost, StepRecorder) replaces the pair with the backend seam
// (P15/P16); the drafters still take the concrete model (as<Qwen35>()) until they move behind Drafter/TargetTaps (P13).
#pragma once
#import <Metal/Metal.h>
#include <vector>
#include "core/cache.h"
#include "core/model.h"
#include "core/step.h"

struct CacheStore;
struct Tree;

// The command-buffer policy of a step (today Qwen35's commit_early / early / cb_split / no_split_step / ane_rows).
namespace spec { struct TargetTaps; }

struct StepHooks {
  virtual ~StepHooks() = default;
  // Layers per command buffer (0 = one buffer). The scheduler turns it off for host-built tree steps.
  virtual int split() const = 0;
  virtual void set_split(int layers) = 0;
  // This step runs as one command buffer (Flash-Next prompt steps).
  virtual void set_no_split(bool) = 0;
  // Rows of the Neural Engine split a step of T rows takes (0 = none). Such a step runs while it is encoded, so
  // anything the host writes into its inputs must be in place before encode_step.
  virtual int ane_rows(int T) const = 0;
  // Commit cb now (the GPU starts on it while the host encodes the rest) and continue in a new one.
  virtual void commit_early(id<MTLCommandBuffer> __strong& cb) = 0;
  // The command buffers committed early this step: the caller checks them for errors, then clears the list.
  virtual std::vector<id<MTLCommandBuffer>>& early_buffers() = 0;
};

struct Model {
  virtual ~Model() = default;
  virtual core::ModelInfo info() const = 0;
  virtual core::DeviceCaps caps() const = 0;
  virtual core::Capacity capacity() const = 0;
  virtual const core::CacheLayout& layout() const = 0;
  virtual CacheStore& caches() = 0;
  virtual size_t slot_bytes() const = 0;  // state bytes of one slot (layout().slot_bytes())
  // (Re)allocate the paged KV pool for n blocks (the server sizes it from what the rest leaves of the GPU budget).
  virtual void alloc_kv(int n_blocks) = 0;

  // Speculative verify: size the verify scratch (logits for every verify row, hidden captures at `layers`, rollback
  // tapes) for blocks of `block` rows; rows > 0 caps the verify rows of a step (core::SpecSizing). A second call
  // is a no-op. set_verify(true) turns verify on (argmax for every output row, accept, rollback).
  virtual void enable_spec(const std::vector<int>& layers, int block, int rows = 0) = 0;
  virtual void set_verify(bool on) = 0;
  virtual core::SpecCaps spec_caps() const = 0;

  // One step: plan and upload h (returns its token rows T), install host-built token trees for verify sequence b, encode
  // the forward pass (and the verify head) into cb, then read the outputs once cb has completed.
  virtual int set_batch(const core::StepHost& h) = 0;
  virtual void set_tree(int b, int pos0, const Tree& t) = 0;
  virtual void encode_step(id<MTLCommandBuffer> __strong& cb, int T, int S) = 0;
  virtual core::StepResult result(int T, int S) const = 0;
  virtual StepHooks& hooks() = 0;
  // What a drafter may use of this model (src/spec/drafter.h); nullptr: no drafter can attach (refactor P13).
  virtual spec::TargetTaps* taps() { return nullptr; }

  template <class M> M* as() { return dynamic_cast<M*>(this); }
};

// The backend seam, device facet (refactor P15; PLAN.md §2 "Backend interface" / "Per-step handle", 03 §2.4). Plain
// C++: no Metal or CUDA types. Everything above this header (scheduler, SSD tier, drafter policy, server) talks to a
// backend through it; the Metal implementation is src/backend/metal/backend.h (it wraps Gpu / Enc). The op-factory
// facet (linear, moe, attention, ... built at load) is P16.
//
// - Buffer / Usage / MemInfo: device memory (alloc, release, upload) and the budget the loader and the KV sizing read.
// - StepRecorder: one per step. Models, drafters and cache copies record into it; the runtime flushes (the GPU starts
//   on what was recorded while the host records the rest), waits for flushed work at host points, submits and waits.
// - StepProgram: a recorded step replayed for a shape bucket (Metal ICB, CUDA graph). A stub until P29+: record()
//   returns nullptr and callers record every step.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include "model.h"  // core::DeviceCaps

namespace ops {

enum class Usage { Weights, KV, State, Scratch, Staging };

// A device allocation. `host` is valid on unified memory (Apple GPUs, the Spark's GB10); `handle` is the backend's
// own object (Metal: a retained id<MTLBuffer>).
struct Buffer {
  void* host = nullptr;
  void* handle = nullptr;
  size_t bytes = 0;
};

struct MemInfo {
  size_t budget = 0;     // what the device lets this process keep resident (Metal: recommendedMaxWorkingSetSize)
  size_t allocated = 0;  // what is allocated now
};

// The weight formats the backend's kernels read natively (the loader converts anything else, 03 §1.3).
struct Formats {
  bool affine4 = false, affine8 = false, bf16 = false, mxfp4 = false, mxfp8 = false, fp8 = false, nvfp4 = false;
};

// Where one step's time went, in the backend's clock (seconds; only differences mean anything): the recorder's
// creation, submit() and the return of wait() on the host; the first submission's driver hand-off and GPU start, the
// last submission's GPU end, the GPU's busy time summed over the step's submissions, and their count (X1 stage 1).
// A field a backend cannot observe stays 0 (= not measured). kernel0 / gpu0 are when the first submission was handed
// to the driver and when it STARTED on the GPU (not when it was recorded): with a previous step still in flight
// (lookahead) that start includes the time queued behind it.
struct StepTimes {
  double begin = 0, submit = 0, wake = 0, kernel0 = 0, gpu0 = 0, gpu1 = 0, busy = 0;
  int subs = 0;
};

struct StepRecorder {
  virtual ~StepRecorder() = default;
  // Close the current pass (a compute or copy encoder on Metal). The next record opens a new one.
  virtual void end_pass() = 0;
  // Submit what was recorded so far and continue recording in a new submission (Metal: commit the command buffer and
  // start another; the GPU works on it while the host records the rest).
  virtual void flush() = 0;
  // Host point: wait until the work of the last flush() completed (host-built inputs then go into later work).
  virtual void wait_flushed() = 0;
  // Submit the rest of the step, then wait for all of it.
  virtual void submit() = 0;
  virtual void wait() = 0;
  // After wait(): the step's error (empty: none), from every submission of the step.
  virtual std::string error() = 0;
  // Debug: GPU milliseconds of the last submission, and one line of every submission's GPU start..end.
  virtual double gpu_ms() const = 0;
  virtual void report_parts(FILE* f) const = 0;
  // After wait() and before error(): the step's times. false: the backend does not report them.
  virtual bool times(StepTimes& t) const { (void)t; return false; }
};

// A recorded step for one shape bucket (P29+: ICB on Metal, CUDA graphs).
struct ShapeBucket {
  int T = 0, S = 0;
};
struct StepProgram {
  virtual ~StepProgram() = default;
  virtual void replay(StepRecorder& r) = 0;
};

struct Backend {
  virtual ~Backend() = default;
  virtual const char* name() const = 0;
  virtual Buffer alloc(size_t bytes, Usage u) = 0;
  virtual void release(Buffer& b) = 0;
  virtual void upload(const Buffer& b, size_t off, const void* src, size_t n) = 0;
  virtual MemInfo mem() const = 0;
  virtual const Formats& formats() const = 0;
  // The device's facts (cores, tensor units); a model adds its own route facts (Model::caps).
  virtual core::DeviceCaps caps() const = 0;
  virtual std::unique_ptr<StepRecorder> begin_step() = 0;
  // A recorded program for the bucket, built by `rec` on first use; nullptr: not supported (record every step).
  virtual StepProgram* record(const ShapeBucket& b, const std::function<void(StepRecorder&)>& rec) {
    (void)b, (void)rec;
    return nullptr;
  }
};

}  // namespace ops

// The Metal backend's device facet (refactor P15; src/core/backend.h): ops::Backend over Gpu, and the step recorder
// over one command buffer at a time. Objective-C++.
//
// MetalStepRecorder keeps the command buffer, the open compute encoder (Enc) or blit encoder of the current pass, and
// the buffers flushed this step (Gpu::early: the model's own CB_SPLIT commits go there too, so error() and
// report_parts() see every submission of the step). Code that records into a step takes the recorder and uses
// metal::rec(r).enc() / .blit() / .cb, which are the same objects the scheduler's own Enc and command buffer were.
#pragma once
#import <Metal/Metal.h>
#include <mach/mach_time.h>
#include <memory>
#include <optional>
#include <string>
#include "../../core/backend.h"
#include "gpu.h"

namespace metal {

// CACurrentMediaTime's clock (mach_absolute_time in seconds): the base of GPUStartTime / GPUEndTime.
inline double media_time() {
  static const mach_timebase_info_data_t tb = [] { mach_timebase_info_data_t t; mach_timebase_info(&t); return t; }();
  return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}

struct StepRecorder final : ops::StepRecorder {
  Gpu& g;
  id<MTLCommandBuffer> cb;
  std::optional<Enc> e;
  id<MTLBlitCommandEncoder> b = nil;
  id<MTLCommandBuffer> flushed = nil;  // the last buffer flush() committed
  double t_begin = 0, t_submit = 0, t_wake = 0;  // media_time(): the clock of GPUStartTime / GPUEndTime
  explicit StepRecorder(Gpu& g) : g(g), cb([g.queue commandBuffer]), t_begin(media_time()) {}

  // The open compute encoder of the current pass (opened on first use; a copy pass is closed first).
  Enc& enc() {
    if (b) { [b endEncoding]; b = nil; }
    if (!e) e.emplace(g, cb);
    return *e;
  }
  // The open blit encoder of the current pass (a compute pass is closed first).
  id<MTLBlitCommandEncoder> blit() {
    if (e) { e->end(); e.reset(); }
    if (!b) b = [cb blitCommandEncoder];
    return b;
  }
  void end_pass() override {
    if (e) { e->end(); e.reset(); }
    if (b) { [b endEncoding]; b = nil; }
  }
  void flush() override {
    end_pass();
    [cb commit];
    g.early.push_back(cb);
    flushed = cb;
    cb = [g.queue commandBuffer];
  }
  void wait_flushed() override { [flushed waitUntilCompleted]; }
  void submit() override {
    end_pass();
    [cb commit];
    t_submit = media_time();
  }
  void wait() override {
    [cb waitUntilCompleted];
    t_wake = media_time();
  }
  bool times(ops::StepTimes& t) const override {
    t = {};
    t.begin = t_begin, t.submit = t_submit, t.wake = t_wake;
    auto add = [&](id<MTLCommandBuffer> c) {
      if (!t.subs) t.kernel0 = c.kernelStartTime, t.gpu0 = c.GPUStartTime;
      t.gpu1 = c.GPUEndTime;
      t.busy += c.GPUEndTime - c.GPUStartTime;
      t.subs++;
    };
    for (id<MTLCommandBuffer> c : g.early) add(c);
    add(cb);
    return true;
  }
  std::string error() override {
    NSError* err = cb.error;
    for (id<MTLCommandBuffer> c : g.early)
      if (c.error) err = c.error;
    g.early.clear();
    return err ? std::string(err.localizedDescription.UTF8String) : std::string();
  }
  double gpu_ms() const override { return (cb.GPUEndTime - cb.GPUStartTime) * 1e3; }
  void report_parts(FILE* f) const override {
    if (g.early.empty()) return;
    fprintf(f, "    early command buffers (GPU start..end ms, relative to the first):");
    const double g0 = g.early[0].GPUStartTime;
    for (id<MTLCommandBuffer> c : g.early) fprintf(f, " %.1f..%.1f", (c.GPUStartTime - g0) * 1e3, (c.GPUEndTime - g0) * 1e3);
    fprintf(f, " | last %.1f..%.1f\n", (cb.GPUStartTime - g0) * 1e3, (cb.GPUEndTime - g0) * 1e3);
  }
};

// The Metal recorder behind an ops::StepRecorder (every recorder in a Metal process is one).
inline StepRecorder& rec(ops::StepRecorder& r) { return static_cast<StepRecorder&>(r); }

struct Backend final : ops::Backend {
  Gpu& g;
  ops::Formats fmts;
  explicit Backend(Gpu& g) : g(g) {
    fmts.affine4 = fmts.affine8 = fmts.bf16 = fmts.mxfp4 = fmts.mxfp8 = true;
  }
  const char* name() const override { return "metal"; }
  ops::Buffer alloc(size_t bytes, ops::Usage u) override {
    (void)u;
    id<MTLBuffer> m = g.alloc(bytes);
    ops::Buffer r;
    r.host = m.contents, r.bytes = bytes;
    r.handle = (void*)CFBridgingRetain(m);
    return r;
  }
  void release(ops::Buffer& r) override {
    if (!r.handle) return;
    id<MTLBuffer> m = (id<MTLBuffer>)CFBridgingRelease(r.handle);
    g.release(m);
    r = ops::Buffer();
  }
  void upload(const ops::Buffer& r, size_t off, const void* src, size_t n) override {
    memcpy((char*)r.host + off, src, n);  // shared storage: the host pointer is the buffer
  }
  ops::MemInfo mem() const override { return {(size_t)g.dev.recommendedMaxWorkingSetSize, (size_t)g.dev.currentAllocatedSize}; }
  const ops::Formats& formats() const override { return fmts; }
  core::DeviceCaps caps() const override {
    core::DeviceCaps c;
    c.cores = g.cores, c.tensor_units = g.nax;
    return c;
  }
  std::unique_ptr<ops::StepRecorder> begin_step() override { return std::make_unique<StepRecorder>(g); }
};

}  // namespace metal

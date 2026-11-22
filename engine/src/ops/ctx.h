// What an op is built for, one type for every op family (refactor P11b, unified in P16): the device, the step
// capacity, a weight arena and a command-buffer runner. The Qwen-family LinearOps (src/ops/linear.h) reads g and
// max_tokens; Hy4's ops (src/ops/base.h, ops.h) also use the arena, scratch and run(). The runner's fields (HY_PROF,
// HY_GPU_TIME) are read when an OpCtx is constructed and only act inside run().
#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "../backend/metal/gpu.h"

namespace ops {

// Weight arena: streamed layers read into one preallocated buffer (reset per layer), never fresh Metal allocations
// (on the 256 freed per-layer buffers were not returned: glm5f, 20 Nov).
struct Arena {
  id<MTLBuffer> b = nil;
  size_t cap = 0, off = 0;
  BufRef take(size_t n) {
    const size_t o = (off + 255) & ~(size_t)255;
    if (o + n > cap) { fprintf(stderr, "ops: arena of %.2f GiB too small\n", cap / 1073741824.0); exit(1); }
    off = o + n;
    return BufRef(b, o);
  }
};

struct OpCtx {
  Gpu& g;
  int max_tokens = 0;      // token rows a step may carry (LinearOps sizes its activation scratch for it)
  Arena* arena = nullptr;  // when set, loads go to the arena
  explicit OpCtx(Gpu& g, int max_tokens = 0) : g(g), max_tokens(max_tokens) {}
  BufRef alloc(size_t n) { return arena ? arena->take(n) : BufRef(g.alloc(std::max<size_t>(n, 16))); }
  BufRef scratch(size_t n) {  // never from the arena
    BufRef b(g.alloc(std::max<size_t>(n, 16)));
    scratch_list.push_back({b.buf, std::max<size_t>(n, 16)});
    return b;
  }
  // Every scratch allocation (debug: a bench can poison step scratch between steps to find reads of stale values).
  std::vector<std::pair<id<MTLBuffer>, size_t>> scratch_list;

  // One command buffer, committed and waited (HY_PROF=1: wall time per label). The autorelease pool matters: the
  // command buffer retains every bound buffer.
  std::map<std::string, std::pair<double, long>> prof;
  const char* label = "other";
  static double wall() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  // async: commit without waiting (one queue runs in order); sync() waits for the last committed buffer.
  id<MTLCommandBuffer> last = nil;
  bool gpu_time = getenv("HY_GPU_TIME") && atoi(getenv("HY_GPU_TIME"));
  double gpu_s = 0;  // summed GPU start -> end of committed command buffers (HY_GPU_TIME=1)
  void sync() {
    if (!last) return;
    [last waitUntilCompleted];
    if (last.error) { fprintf(stderr, "ops: GPU error: %s\n", last.error.localizedDescription.UTF8String); exit(1); }
    last = nil;
  }
  void run(const std::function<void(Enc&)>& f, bool async = false) {
    static const bool profiling = getenv("HY_PROF") && atoi(getenv("HY_PROF"));
    if (profiling) async = false;
    const double t0 = profiling ? wall() : 0;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      f(e);
      e.end();
      if (gpu_time) {
        double* acc = &gpu_s;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> b) { *acc += b.GPUEndTime - b.GPUStartTime; }];
      }
      [cb commit];
      last = cb;
      if (!async) sync();
    }
    if (profiling) { auto& p = prof[label]; p.first += wall() - t0; p.second++; }
  }
  void prof_dump(const char* tag) {
    if (prof.empty()) return;
    double tot = 0;
    for (auto& [k, v] : prof) tot += v.first;
    fprintf(stderr, "prof %s: total %.1f ms:", tag, tot * 1e3);
    for (auto& [k, v] : prof) fprintf(stderr, " %s %.1f ms (%ld)", k.c_str(), v.first * 1e3, v.second);
    fprintf(stderr, "\n");
    prof.clear();
  }
};

}  // namespace ops

using ops::OpCtx;  // the Qwen-family code names it unqualified

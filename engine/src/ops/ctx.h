// What an op is built for (refactor P11b; PLAN.md §2): the device and the step capacity. The Qwen-family LinearOps
// (src/ops/linear.h) takes one. Hy4's ops::OpCtx (src/ops/base.h: device, arena, command-buffer runner) is a separate
// type for now; the backend seam (P15/P16) makes them one.
#pragma once
#include "../gpu.h"

struct OpCtx {
  Gpu& g;
  int max_tokens;  // token rows a step may carry
};

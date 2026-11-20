// What the runtime (scheduler, spill tier, server) knows about a loaded model and the GPU it runs on (refactor P10;
// 01-model-runtime.md §2.3 and §7.2, PLAN.md §2). Plain C++: no Metal or backend headers. The model interface itself
// (src/model.h) still names Metal command buffers until the StepRecorder seam (P15).
#pragma once
#include <string>

namespace core {

// The model, as the runtime sees it. Filled once the weights are loaded.
struct ModelInfo {
  std::string family;  // "qwen35" (Qwen3.5/3.6/3.8 and Qwen3), "qwen4" (Flash-Next), "gemma4", "glimmer", "glm_moe_dsa"
  int vocab = 0, hidden = 0;
  bool moe = false;      // routed experts (the spec block policy: shorter blocks, no trees by default)
  // Contexts past `exact_ctx` tokens are not exact (Flash-Next with QSA=0: dense attention only to 2,048 tokens without
  // the sparse indexer; FN_ALLOW_LONG=1 runs it anyway). false: no such limit.
  bool exact_ctx_limited = false;
  bool spill = true;     // the SSD tier may hold this model's caches (proven restored-turn identical)
  // Cache precision options: part of the SSD tier's manifest (the knobs that change what a cache byte means).
  bool kv8 = false, kv4 = false, state_bf16 = false;
  int kv4_rot = 0;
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

}  // namespace core

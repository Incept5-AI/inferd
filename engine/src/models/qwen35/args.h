// Kernel argument structs of the Qwen35 model code (refactor P11c: moved out of src/qwen35.h unchanged). The linears'
// arg structs live in src/ops/linear.h.
#pragma once
#include <cstdint>
#include "../../ops/linear.h"

// Argument structs; must match kernels/common/core.metal.
struct EmbedArgs { int D; };
struct NormArgs { int D, in_stride, out_stride; float eps; };
struct GdnArgs { int S, Hk, Hv, Dk, Dv, conv_dim, proj_stride; float eps; int verify; int sig = 0; };  // sig: sigmoid output gate (Flash-Next)
struct CapArgs { int H, stride, col0; };
struct ReplayArgs { int conv_dim, Hk, Hv, Dk, Dv; };
struct GatherKvArgs { int HD, n, max_blocks, seq, Dh, ns; };
struct GateArgs { int Hq, Dh, row0, proj_stride, gated; };
// MLX steel AttnParams (third_party/mlx/.../steel/attn/params.h)
struct MlxAttnParams {
  int B, H, D, qL, kL, gqa_factor;
  float scale;
  int NQ, NK, NQ_aligned, NK_aligned, qL_rem, kL_rem, qL_off;
  int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
  int window = 0;  // patched steel_attention_nax.h: sliding window
};
struct SplitRed { int M, N, S; };
struct GqaArgs { int T, Hq, Hkv, Dh, max_blocks, splits, chunk, proj_stride; float scale; int qtiles = 1;
                 int own_splits = 0; int ns = 0; int win = 0; int gated = 1; };  // ns: slots per KV head plane (n_blocks * KV_BLOCK)  // own_splits > 0: cascade step, slots [own_splits, splits) hold shared-prefix partials
constexpr int kAttnPartRows = 8192;
// T * splits capacity of the attention partials; kVTopShards moved to step_dev.h
struct AttnArgs { int B, Hq, Hkv, Dh, rot, proj_stride, max_blocks; float eps, theta, scale; int ns;
                  int qs = 0, koff = 0, voff = 0, rpair = 0, rden = 0, vnorm = 0; };  // set per layer in encode_step

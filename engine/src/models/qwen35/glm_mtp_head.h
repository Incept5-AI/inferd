// GLM-5.3's MTP layer (num_nextn_predict_layers 1; zai-org/GLM-5.3-BF16 layer 78) as loaded by Qwen35 (GLM_MTP=<dir>).
//
// The head (DeepSeek-V3 / GLM-5 MTP): at position p it takes the token at p + 1 and the target's last hidden state at p
// (after the final norm, as llama.cpp's glm4-moe and vLLM take it), h = eh_proj([enorm(embed(tok)) | hnorm(hidden)]), runs one
// full GLM layer (MLA attention with its own indexer, MoE) on h, and predicts the token at p + 2 through
// shared_head.norm and the target's lm_head. Its latent KV and indexer keys are one more pool after the target's layers
// (models/qwen35/config.h cache_layout, Layer::idx = cfg.layers). The drafter is models/qwen35/glm_mtp.h.
//
// The checkpoint ships the layer in bf16 only (mlx-community's 4-bit conversion drops it), so Qwen35::load_glm_mtp
// reaches the 4-bit loader's layout at load: the same fusions (in_proj = [q_a | kv_a | indexer wk | weights_proj],
// qb = [q_b | indexer wq_b], experts' gate|up stacked per expert), kv_b split into embed_q / unembed_out as mlx-lm's
// sanitize does (deepseek_v32.py), and every matrix quantized to MLX affine 4-bit, group 64.
#pragma once
#include "layer.h"

struct GlmMtpHead {
  Layer ly;
  QLinear eh;                   // eh_proj [H, 2H]
  BufRef enorm, hnorm, snorm;   // enorm / hnorm (RMSNorm weights), shared_head.norm
  double load_s = 0;            // seconds to read and quantize
};

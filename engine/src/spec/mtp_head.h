// An MTP head's weights and the target's LayerRunner (refactor P13b; 01-model-runtime.md §3.2, PLAN.md P13).
//
// - MtpHead: Qwen3.8-Flash-Next's multi-token-prediction head (mtp.*): the pre-fusion norms and projections, one
//   decoder layer of the target's architecture (gated attention + MoE, hyper-connections) and its own final mixer. It
//   shares embed_tokens and lm_head with the target. Its KV pool is an ordinary entry of the target's CacheLayout
//   (models/qwen35/config.h cache_layout: one PagedKV pool after the target's attention layers, Layer::idx = that pool),
//   so paging, block tables and slot copies treat it like every other pool.
// - LayerRunner: what an autoregressive head drafter runs of its target. The head's layer and mixer are of the
//   target's architecture, so the target loads them (at its own load point: same allocation order, flipped with its
//   own linears for W4A8) and runs them over a hidden-state buffer the drafter owns, inside the step's command buffer.
//   The drafter (models/qwen4/mtp.h) never encodes a target layer itself.
#pragma once
#include "../backend/metal/gpu.h"
#include "../weights.h"
#include "../models/qwen35/layer.h"

namespace spec {

struct MtpHead {
  Layer ly;                    // the decoder layer; ly.idx = its KV pool
  Layer::Hyper mixer;          // the final hyper-connection mixer
  QLinear fc_e, fc_h;          // fc_embedding, fc_hidden
  BufRef norm_e, norm_h;       // raw (zero-centred) weights: hc_norm applies 1 + w
};

struct LayerRunner {
  virtual ~LayerRunner() = default;
  // The head's layer over the current batch's T rows (S sequences), on `hidden` [T, hc * H] in place of the target's
  // residual streams; the layer's linears are flushed before it returns.
  virtual void run_layer(Enc& e, id<MTLCommandBuffer> __strong& cb, Layer& ly, BufRef& hidden, int T, int S) = 0;
  // The head's mixer over `hidden`'s first T rows into out [T, H] (the target's hyper_pre without injection).
  virtual void run_mixer(Enc& e, const Layer::Hyper& mx, BufRef& hidden, int T, const BufRef& out) = 0;
};

}  // namespace spec

// One decoder layer's weights (refactor P11c: moved out of src/qwen35.h unchanged).
#pragma once
#include "../../moe.h"
#include "../../weights.h"

struct Layer {
  bool linear;
  BufRef in_norm, post_norm;
  QLinear in_proj, out_proj;  // GDN: [qkv|z|b|a] and out_proj. Attention: [q|k|v] and o_proj.
  QLinear gate_up, down;  // MoE: the shared expert
  MoeW router, egu, edown;  // MoE: router (+ shared gate row), routed experts' gate|up and down
  BufRef conv_w, A_log, dt_bias, gdn_norm;  // GDN only
  BufRef q_norm, k_norm;                    // attention only
  BufRef post_attn_norm, post_ffn_norm;     // sandwich norms (Glimmer), applied to the block outputs
  int window = 0, rot = 0;                  // per-layer sliding window and rotary dims
  int hkv = 0, dh = 0, proj = 0;            // attention: kv heads, head dim, in_proj row length
  bool gated = true, k_eq_v = false;        // attention output gate in q_proj (Qwen/Glimmer); V = K projection
  float theta = 0, scalar = 1;              // rope base; Gemma's per-layer output scalar
  struct Hyper { BufRef norm; QLinear dn, up; };  // Flash-Next hyper-connection: norm, [down | inject] (padded), up
  Hyper ahc, mhc;
  bool ple = false;                         // Flash-Next per-layer n-gram embedding
  QLinear ple_kv;                           // [key_proj (hc * H) | value_proj (H)]
  BufRef ple_nk, ple_nq, ple_nc, ple_conv;  // norm_key / norm_query / norm_conv weights, conv [hc * H, K]
  int idx;                                  // index among layers of its kind (state/KV pool slot)
  QLinear iproj;                            // QSA indexer: index_qk_proj [Hi queries | 1 key] x qsa_dim
  BufRef iqn, ikn;                          // QSA q_layernorm / k_layernorm weights (zero-centred, raw)
  bool has_qsa = false;
  int iproj_fused = 0;                      // > 0: index rows are in_proj's rows from here (FN_FUSE_IPROJ)
};

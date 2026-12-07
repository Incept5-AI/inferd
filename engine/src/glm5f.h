// GLM-5.3-Flash (glm5_next / glm5_next_text) in inferd: first light (2026-11-20, branch glm5flash).
// One sequence, the whole prompt at once, dense causal MLA (exact while the DSA indexer's candidate windows cover the
// prefix: <= index_topk tokens, ~2048), no KV paging, no scheduler. Purpose: correct logits against oMLX 0.8.0
// (the tool that wrote the oQ4e checkpoint; used as a numerical reference only, no code copied), then the engine paths (paged latent KV, KDA state slots, DSA, MTP).
// Architecture: 45 layers (34 KDA linear attention, 11 NoPE MLA) with mHC hyper-connections (4 streams, Sinkhorn),
// MoE 288 experts top 8 (sigmoid + bias, x2.5) plus a shared expert, layers 0-2 dense; clamped SwiGLU (10).
// Weights: format-abstracted through load_qw (MLX affine 4/8-bit today; HF bf16 / FP8 / MXFP and GGUF are the
// load-time conversions to add there, see flash-hy4/LOG.md).
#pragma once
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <cstring>
#include <string>
#include <vector>
#include <fcntl.h>
#include <set>
#include "weights.h"
#include "core/config.h"

struct G5Args { int T, D, H, n, stride; float eps; };
struct G5Gemm { int M, N, K, xr; };  // = GemmArgs (src/qwen35.h; kernels/common/core.metal qmv4 / qmv8)
#ifndef INFERD_EMBED_ARGS
struct EmbedArgs { int D; };  // as src/qwen35.h (kernels/common/core.metal embed4 / embed8)
#endif

// A quantized weight, possibly a stack [E][N][K] (experts, MultiLinear heads); at(e) is matrix e as a QLinear.
struct QW {
  QLinear q;
  int E = 1;
  size_t wq_stride = 0, s_stride = 0;
  QLinear at(int e) const {
    QLinear r = q;
    r.wq = q.wq.at((size_t)e * wq_stride);
    r.s = q.s.at((size_t)e * s_stride);
    r.b = q.b.at((size_t)e * s_stride);
    return r;
  }
};

// Streaming arena: when set, layer weights are read into one preallocated buffer (reset per layer) instead of fresh
// Metal allocations. Freed per-layer buffers were not returned to the system on the 256 (RSS grew ~3.7 GiB a layer,
// 20 Nov, cause not found yet), so the streaming paths never allocate per layer.
struct G5Arena {
  id<MTLBuffer> b = nil;
  size_t cap = 0, off = 0;
  BufRef take(size_t n) {
    const size_t o = (off + 255) & ~(size_t)255;
    if (o + n > cap) { fprintf(stderr, "glm5f: arena of %.2f GiB too small\n", cap / 1073741824.0); exit(1); }
    off = o + n;
    return BufRef(b, o);
  }
};
inline G5Arena* g5_arena = nullptr;
inline BufRef g5_alloc(Gpu& g, size_t n) { return g5_arena ? g5_arena->take(n) : BufRef(g.alloc(std::max<size_t>(n, 16))); }
inline BufRef g5_load(Gpu& g, const Checkpoint& ck, const std::string& name) {
  auto& ti = ck.info(name);
  BufRef r = g5_alloc(g, ti.nbytes);
  ck.read_into(ti, r.ptr<char>(), ti.nbytes);
  return r;
}

// MLX quantization of one tensor prefix from config.json's "quantization" block: the per-tensor override (keyed by
// the prefix, with or without a "language_model." head) else the default. Review 20 Nov: the group was assumed 64
// from the shapes, so a 4-bit group-128 tensor would have been taken for 8-bit group 64 and loaded as garbage.
struct G5QSpec { int bits = 4, gs = 64; };
inline G5QSpec g5_qspec(const Checkpoint& ck, const std::string& prefix) {
  G5QSpec s;
  const json::Value& c = ck.config;
  const json::Value* q = c.has("quantization") ? &c["quantization"] : c.has("quantization_config") ? &c["quantization_config"] : nullptr;
  if (!q) return s;
  if (q->has("bits")) s.bits = (*q)["bits"].i();
  if (q->has("group_size")) s.gs = (*q)["group_size"].i();
  std::string alt = prefix.rfind("language_model.", 0) == 0 ? prefix.substr(15) : "language_model." + prefix;
  for (const std::string& k : {prefix, alt})
    if (q->has(k) && (*q)[k].has("bits")) {
      s.bits = (*q)[k]["bits"].i();
      if ((*q)[k].has("group_size")) s.gs = (*q)[k]["group_size"].i();
      break;
    }
  return s;
}

// The format switch: every linear goes through here. Today: MLX affine (U32 packed, bf16 scales/biases), 4 or 8 bits,
// any group that is a multiple of 64 (larger groups are expanded to 64 at load: each scale/bias repeated, exact).
inline QW load_qw(Gpu& g, const Checkpoint& ck, const std::string& p) {
  auto& w = ck.info(p + ".weight");
  if (w.dtype != "U32") {
    fprintf(stderr, "%s: %s weights need a load-time conversion to the engine format (not built yet)\n", p.c_str(),
            w.dtype.c_str());
    exit(1);
  }
  auto& sc = ck.info(p + ".scales");
  const int rank = (int)w.shape.size();
  if ((rank != 2 && rank != 3) || sc.shape.size() != (size_t)rank) ck.reject(p + ".weight", "expected rank 2 or 3");
  ck.need_dtype(p + ".scales", "BF16");
  ck.need_dtype(p + ".biases", "BF16");
  QW r;
  r.E = rank == 3 ? (int)w.shape[0] : 1;
  const int N = (int)w.shape[rank - 2], wk = (int)w.shape[rank - 1], G = (int)sc.shape[rank - 1];
  const G5QSpec qs = g5_qspec(ck, p);
  if (qs.bits != 4 && qs.bits != 8) ck.reject(p + ".weight", "unsupported bits " + std::to_string(qs.bits) + " (4 or 8)");
  if (qs.gs < 64 || qs.gs % 64) ck.reject(p + ".scales", "unsupported group " + std::to_string(qs.gs) + " (a multiple of 64)");
  const int K = G * qs.gs, bits = qs.bits;
  if ((int64_t)wk * 32 != (int64_t)K * bits)
    ck.reject(p + ".weight", "shape disagrees with config quantization (" + std::to_string(bits) + " bits, group " +
                             std::to_string(qs.gs) + ")");
  r.q.wq = g5_load(g, ck, p + ".weight");  // Checkpoint reads past the file cache for big checkpoints (weights.h, 1x)
  const int rep = qs.gs / 64, G64 = G * rep;
  if (rep == 1) {
    r.q.s = g5_load(g, ck, p + ".scales");
    r.q.b = g5_load(g, ck, p + ".biases");
  } else {  // group 128/192/...: each group's scale and bias repeated for its 64-column subgroups (the codes are kept)
    for (int which = 0; which < 2; which++) {
      auto& ti = ck.info(p + (which ? ".biases" : ".scales"));
      std::vector<uint16_t> src(ti.nbytes / 2);
      ck.read_into(ti, (char*)src.data(), ti.nbytes);
      BufRef d = g5_alloc(g, src.size() * rep * 2);
      uint16_t* o = d.ptr<uint16_t>();
      for (size_t i = 0; i < src.size(); i++)
        for (int j = 0; j < rep; j++) o[i * rep + j] = src[i];
      (which ? r.q.b : r.q.s) = d;
    }
  }
  r.q.N = N;
  r.q.K = K;
  r.q.bits = bits;
  r.wq_stride = (size_t)N * wk * 4;
  r.s_stride = (size_t)N * G64 * 2;
  return r;
}

// A small float tensor (BF16 / F16 / F32) as f32 on the GPU.
inline std::vector<float> read_f32(const Checkpoint& ck, const std::string& name) {
  auto& ti = ck.info(name);
  const size_t n = ti.nbytes / (ti.dtype == "F32" ? 4 : 2);
  std::vector<float> f(n);
  if (ti.dtype == "F32") { ck.read_into(ti, f.data(), n * 4); return f; }
  std::vector<uint16_t> h(n);
  ck.read_into(ti, h.data(), n * 2);
  for (size_t i = 0; i < n; i++) {
    if (ti.dtype == "BF16") { uint32_t u = (uint32_t)h[i] << 16; memcpy(&f[i], &u, 4); }
    else if (ti.dtype == "F16") f[i] = (float)*(const _Float16*)&h[i];
    else ck.reject(name, "expected a float tensor, got " + ti.dtype);
  }
  return f;
}
inline BufRef load_f32(Gpu& g, const Checkpoint& ck, const std::string& name) {
  auto f = read_f32(ck, name);
  BufRef b = g5_alloc(g, f.size() * 4);
  memcpy(b.ptr<char>(), f.data(), f.size() * 4);
  return b;
}
// A float tensor whose every value is bf16-exact, stored as bf16 (P19q: the mHC fn matrices; Jundot keeps them fp32
// with zero low halves, pipenetwork stores bf16). Kernels widen each value back to the same fp32 operand. Empty when
// any value is not exact.
inline BufRef load_f32_as_b16(Gpu& g, const Checkpoint& ck, const std::string& name) {
  auto f = read_f32(ck, name);
  for (float v : f) { uint32_t u; memcpy(&u, &v, 4); if (u & 0xffffu) return {}; }
  BufRef b = g5_alloc(g, f.size() * 2);
  for (size_t i = 0; i < f.size(); i++) { uint32_t u; memcpy(&u, &f[i], 4); b.ptr<uint16_t>()[i] = (uint16_t)(u >> 16); }
  return b;
}
// A float tensor as bf16 (norm weights, conv weights).
// G5_IGATE_LM=1 (the single-user gap on a Mac Studio M5 Ultra 512 GB, item 5): the indexer pool gate [H][D] bf16 is stored lane-major,
// Wl[j][b][lane][8] = W[j][lane + 32 * (8 * b + i)], for g5_mm_raw_lm (each lane sums the same products in the same
// order as g5_mm_raw; a simdgroup reads 512 contiguous bytes a block instead of 64). Needs D % 256 == 0.
inline bool g5_igate_lm(int D) { static const bool on = knob::i(KN::G5_IGATE_LM); return on && D % 256 == 0; }
inline int g5_mm_raw_nj(int D) {  // gate rows a simdgroup: 1, or G5_IGATE_LM = 2 / 4
  static const int k = knob::i(KN::G5_IGATE_LM);
  return g5_igate_lm(D) && (k == 2 || k == 4) ? k : 1;
}
inline const char* g5_mm_raw_k(int D) {
  const int nj = g5_mm_raw_nj(D);
  return !g5_igate_lm(D) ? "g5_mm_raw" : nj == 4 ? "g5_mm_raw_lm4" : nj == 2 ? "g5_mm_raw_lm2" : "g5_mm_raw_lm";
}
inline void g5_lane_major(BufRef b, int H, int D) {
  uint16_t* h = b.ptr<uint16_t>();
  std::vector<uint16_t> row(D);
  for (int j = 0; j < H; j++) {
    uint16_t* r = h + (size_t)j * D;
    memcpy(row.data(), r, (size_t)D * 2);
    for (int bb = 0; bb < D / 256; bb++)
      for (int l = 0; l < 32; l++)
        for (int i = 0; i < 8; i++) r[(bb * 32 + l) * 8 + i] = row[l + 32 * (8 * bb + i)];
  }
}
inline BufRef load_b16(Gpu& g, const Checkpoint& ck, const std::string& name) {
  auto f = read_f32(ck, name);
  BufRef b = g5_alloc(g, f.size() * 2);
  uint16_t* h = b.ptr<uint16_t>();
  for (size_t i = 0; i < f.size(); i++) {
    uint32_t u;
    memcpy(&u, &f[i], 4);
    u += 0x7fff + ((u >> 16) & 1);  // round to nearest even
    h[i] = (uint16_t)(u >> 16);
  }
  return b;
}

struct Glm5Flash {
  Gpu& g;
  int D = 0, V = 0, L = 0, E = 0, topk = 0, Hl = 64, Dl = 128, Hm = 64, qlora = 0, kvlora = 0, dqk = 0, dv = 0;
  int sinkhorn = 20, inter = 0, moe_inter = 0, first_dense = 3, idx_topk = 2048;
  float eps = 1e-5f, lower = -5.f, scale_r = 2.5f, limit = 10.f;
  std::vector<bool> linear;
  struct Layer {
    bool linear = false, moe = false;
    BufRef in_norm, post_norm, ahc_fn, ahc_base, ahc_scale, fhc_fn, fhc_base, fhc_scale;
    BufRef ahc_fnh, fhc_fnh;  // bf16 copies of the fn matrices (P19q), empty unless bf16-exact
    BufRef routerh;           // bf16 copy of the fp32 router (#67 b; m1 decode), empty unless bf16-exact
    QW q, k, v, fa, ga, b, fb, gb, o;          // KDA
    BufRef conv_w, A_log, dt_bias, onorm;
    QW q_a, q_b, kv_a, eq, uo, o_mla;           // MLA
    BufRef q_a_norm, kv_a_norm;
    QW iq, ik, iw;                              // DSA indexer (wq_b, wk, weights_proj)
    BufRef ik_w, ik_b, igate, iape;             // k_norm (LayerNorm), kpool compress gate [128][D] / ape [4][128]
    QW gate, up, down;                          // dense MLP or shared expert
    QW sw_gate, sw_up, sw_down;                 // routed experts
    BufRef router, ebias;
  };
  QW embed, lm_head;
  BufRef final_norm;

  Glm5Flash(Gpu& g, const Checkpoint& ck) : g(g) {
    auto& c0 = ck.config;
    const json::Value& c = c0.has("text_config") ? c0["text_config"] : c0;
    D = (int)c["hidden_size"].n;
    V = (int)c["vocab_size"].n;
    L = (int)c["num_hidden_layers"].n;
    E = (int)c["n_routed_experts"].n;
    topk = (int)c["num_experts_per_tok"].n;
    Hm = (int)c["num_attention_heads"].n;
    qlora = (int)c["q_lora_rank"].n;
    kvlora = (int)c["kv_lora_rank"].n;
    dqk = (int)c["qk_nope_head_dim"].n;
    dv = (int)c["v_head_dim"].n;
    inter = (int)c["intermediate_size"].n;
    moe_inter = (int)c["moe_intermediate_size"].n;
    first_dense = (int)c["first_k_dense_replace"].n;
    eps = (float)c["rms_norm_eps"].n;
    scale_r = (float)c["routed_scaling_factor"].n;
    if (c.has("swiglu_limit")) limit = (float)c["swiglu_limit"].n;
    if (c.has("hc_sinkhorn_iters")) sinkhorn = (int)c["hc_sinkhorn_iters"].n;
    idx_topk = (int)c["index_topk"].n;
    if ((int)c["index_kpool"].n != 4 || (int)c["index_n_heads"].n != 32 || (int)c["index_head_dim"].n != 128 ||
        idx_topk != 2048) {
      fprintf(stderr, "glm5f: unsupported DSA indexer shape (kpool 4, 32 x 128 heads, top 2048)\n");
      exit(1);
    }
    const json::Value& la = c["linear_attn_config"];
    Hl = (int)la["num_heads"].n;
    Dl = (int)la["head_dim"].n;
    if (la.has("gate_lower_bound")) lower = (float)la["gate_lower_bound"].n;
    if ((int)c["hc_mult"].n != 4 || Dl != 128 || (int)la["short_conv_kernel_size"].n != 4 || kvlora != 512 ||
        (int)c["qk_rope_head_dim"].n != 0 || D > 4096) {
      fprintf(stderr, "glm5f: unsupported shape (hc_mult 4, KDA head 128, conv 4, kv_lora 512, NoPE, hidden <= 4096)\n");
      exit(1);
    }
    linear.resize(L);
    for (int i = 0; i < L; i++) linear[i] = c["layer_types"][i].s == "linear_attention";
    const std::string P = ck.has("language_model.model.embed_tokens.weight") ? "language_model." : "";
    embed = load_qw(g, ck, P + "model.embed_tokens");
    lm_head = load_qw(g, ck, P + "lm_head");
    final_norm = load_b16(g, ck, P + "model.norm.weight");
    ckp = &ck;
    P_ = P;
    sparse.resize(L);
    for (int i = 0; i < L; i++) sparse[i] = i >= first_dense && c["mlp_layer_types"][i].s == "sparse";
    // forward_all streams the weights layer by layer (load_layer). Reads bypass the file cache for checkpoints over 40%
    // of RAM (Checkpoint::nocache, page-aligned bounce reads, glm53 4f37de3): 1x the weights in RAM.
  }

  const Checkpoint* ckp = nullptr;
  std::string P_;
  std::vector<bool> sparse;
  Layer load_layer(int i) {
    const Checkpoint& ck = *ckp;
    const std::string& P = P_;
    Layer y;
    const std::string p = P + "model.layers." + std::to_string(i) + ".";
    y.linear = linear[i];
    y.moe = sparse[i];
    y.in_norm = load_b16(g, ck, p + "input_layernorm.weight");
    y.post_norm = load_b16(g, ck, p + "post_attention_layernorm.weight");
    y.ahc_fn = load_f32(g, ck, p + "attn_hc.fn");
    y.ahc_base = load_f32(g, ck, p + "attn_hc.base");
    y.ahc_scale = load_f32(g, ck, p + "attn_hc.scale");
    y.fhc_fn = load_f32(g, ck, p + "ffn_hc.fn");
    y.fhc_base = load_f32(g, ck, p + "ffn_hc.base");
    y.fhc_scale = load_f32(g, ck, p + "ffn_hc.scale");
    if (knob::i(KN::G5_HC_FUSE)) {  // decode-sized boundaries read the bf16 copy (P19q; ~72 MB a model)
      y.ahc_fnh = load_f32_as_b16(g, ck, p + "attn_hc.fn");
      y.fhc_fnh = load_f32_as_b16(g, ck, p + "ffn_hc.fn");
    }
    const std::string a = p + "self_attn.";
    if (y.linear) {
      y.q = load_qw(g, ck, a + "q_proj");
      y.k = load_qw(g, ck, a + "k_proj");
      y.v = load_qw(g, ck, a + "v_proj");
      y.fa = load_qw(g, ck, a + "forget_gate.f_a_proj");
      y.fb = load_qw(g, ck, a + "forget_gate.f_b_proj");
      y.ga = load_qw(g, ck, a + "g_a_proj");
      y.gb = load_qw(g, ck, a + "g_b_proj");
      y.b = load_qw(g, ck, a + "b_proj");
      y.o = load_qw(g, ck, a + "o_proj");
      y.conv_w = load_b16(g, ck, a + "conv1d.weight");  // [3C][4][1] or [3C][1][4]: 4 taps per channel either way
      y.A_log = load_f32(g, ck, a + "forget_gate.A_log");
      y.dt_bias = load_f32(g, ck, a + "forget_gate.dt_bias");
      y.onorm = load_b16(g, ck, a + "o_norm.weight");
    } else {
      y.q_a = load_qw(g, ck, a + "q_a_proj");
      y.q_b = load_qw(g, ck, a + "q_b_proj");
      y.kv_a = load_qw(g, ck, a + "kv_a_proj_with_mqa");
      y.eq = load_qw(g, ck, a + "embed_q");
      y.uo = load_qw(g, ck, a + "unembed_out");
      y.o_mla = load_qw(g, ck, a + "o_proj");
      y.q_a_norm = load_b16(g, ck, a + "q_a_layernorm.weight");
      y.kv_a_norm = load_b16(g, ck, a + "kv_a_layernorm.weight");
    y.iq = load_qw(g, ck, a + "indexer.wq_b");
    y.ik = load_qw(g, ck, a + "indexer.wk");
    y.iw = load_qw(g, ck, a + "indexer.weights_proj");
    y.ik_w = load_b16(g, ck, a + "indexer.k_norm.weight");
    y.ik_b = load_b16(g, ck, a + "indexer.k_norm.bias");
    y.igate = load_b16(g, ck, a + "indexer.index_kpool_compress_gate");
    if (g5_igate_lm(D)) g5_lane_major(y.igate, 128, D);
    y.iape = load_f32(g, ck, a + "indexer.index_kpool_compress_ape");
    }
    const std::string m = p + "mlp.";
    if (y.moe) {
      y.gate = load_qw(g, ck, m + "shared_experts.gate_proj");
      y.up = load_qw(g, ck, m + "shared_experts.up_proj");
      y.down = load_qw(g, ck, m + "shared_experts.down_proj");
      y.sw_gate = load_qw(g, ck, m + "switch_mlp.gate_proj");
      y.sw_up = load_qw(g, ck, m + "switch_mlp.up_proj");
      y.sw_down = load_qw(g, ck, m + "switch_mlp.down_proj");
      y.router = load_f32(g, ck, m + "gate.weight");
      if (knob::i(KN::G5_M1)) y.routerh = load_f32_as_b16(g, ck, m + "gate.weight");  // m1_logits_*h (#67 b)
      y.ebias = load_f32(g, ck, m + "gate.e_score_correction_bias");
    } else {
      y.gate = load_qw(g, ck, m + "gate_proj");
      y.up = load_qw(g, ck, m + "up_proj");
      y.down = load_qw(g, ck, m + "down_proj");
    }
    return y;
  }

  // Decode fast paths (refactor P20, G5_FASTR): the largest step they take (8, 16 or 32 rows), the row bucket a kernel
  // instance is compiled for, and qmvf's row tiling. A row's arithmetic does not depend on any of these (dot1 sums each
  // row on its own, in the same order), so bucket and tile choices keep every row's bits.
  static int fastr() {
    static const int v = knob::i(KN::G5_FASTR);
    return v <= 8 ? 8 : v <= 16 ? 16 : 32;
  }
  static int rbucket(int R) { return R <= 1 ? 1 : R <= 2 ? 2 : R <= 4 ? 4 : R <= 8 ? 8 : R <= 16 ? 16 : 32; }
  // qmvf_<..>_b<b>[_g<gi>]: gi row groups of b rows (64 * gi threads, so gi <= 16). Narrow outputs (N <= 8192: the
  // o_proj, decodek sweep): one row a simdgroup; wide outputs: 1 group up to 2 rows, then 2 rows a group.
  static void qf_tile(int mb, bool narrow, int& b, int& gi) {
    gi = narrow ? std::min(mb, 16) : mb <= 2 ? 1 : std::min(mb / 2, 16);
    b = mb / gi;
  }
  static void qf_name(char* nm, size_t n, const char* pre, int mb, bool narrow) {
    int b, gi;
    qf_tile(mb, narrow, b, gi);
    snprintf(nm, n, "%s_b%d", pre, b);
    if (gi > 1) snprintf(nm + strlen(nm), n - strlen(nm), "_g%d", gi);
  }
  // G5_SHAPE (read shapes, 23 Nov; same bits by construction, see kernels/common/qdot.h): "gu=n8_r2,dn=n1_r2,qf=r2_n2,
  // gup=0,dnp=0,qfp=0,rr=0". gu / dn: the m1 gate-up / down instance (simdgroups a threadgroup, weight rows a simdgroup);
  // qf: qmvf's rows a simdgroup and simdgroups a threadgroup for one-row steps (K 4096 / 8192); *p: the weight read-ahead
  // in blocks (1, 3, 7); rr: route once (m1_route2) at one row too. Defaults since 23 Nov (gap): one-row steps gu n4_r1 (gu1_*; G5_SHAPE gu= sets both), rr=1. glm5f_test dcbench G5_SHAPES sweeps sets of these.
  struct Shape { int gu_n = 8, gu_r = 2, gu1_n = 4, gu1_r = 1, dn_n = 1, dn_r = 2, qf_r = 2, qf_n = 2, gup = 0, dnp = 0, qfp = 0, rr = 1,
                 uq = knob::i(KN::G5_M1_UNIQ), uqr = knob::i(KN::G5_M1_UNIQ_MINR); };  // uq / uqr: P21 unique-expert slots
  static Shape parse_shape(const char* c) {
    Shape h;
    for (std::string a = c ? c : ""; !a.empty();) {
      const size_t j = a.find(',');
      const std::string kv = a.substr(0, j);
      a = j == std::string::npos ? "" : a.substr(j + 1);
      const size_t q = kv.find('=');
      if (q == std::string::npos) continue;
      const std::string k = kv.substr(0, q), v = kv.substr(q + 1);
      int x = 0, y = 0;
      if (k == "gu" && sscanf(v.c_str(), "n%d_r%d", &x, &y) == 2) h.gu_n = h.gu1_n = x, h.gu_r = h.gu1_r = y;
      else if (k == "dn" && sscanf(v.c_str(), "n%d_r%d", &x, &y) == 2) h.dn_n = x, h.dn_r = y;
      else if (k == "qf" && sscanf(v.c_str(), "r%d_n%d", &x, &y) == 2) h.qf_r = x, h.qf_n = y;
      else if (k == "gup") h.gup = atoi(v.c_str());
      else if (k == "dnp") h.dnp = atoi(v.c_str());
      else if (k == "qfp") h.qfp = atoi(v.c_str());
      else if (k == "rr") h.rr = atoi(v.c_str());
      else if (k == "uq") h.uq = atoi(v.c_str());
      else if (k == "uqr") h.uqr = atoi(v.c_str());
      else { fprintf(stderr, "glm5f: G5_SHAPE: bad item '%s'\n", kv.c_str()); exit(1); }
    }
    return h;
  }
  static Shape& shape() { static Shape h = parse_shape(knob::raw(KN::G5_SHAPE)); return h; }
  // qmvf instance + grid for a linear of M rows: the default r2_n2 tiling, or G5_SHAPE's at one row (4-bit).
  static void qf_pick(char* nm, size_t n, int bits, int K, int N, int M, bool narrow, int& tgs, int& thr) {
    const Shape& h = shape();
    int b, gi, r = 2, ns = 2, pf = 0;
    qf_tile(rbucket(M), narrow, b, gi);
    if (M == 1 && bits == 4) {
      if ((h.qf_r != 2 || h.qf_n != 2) && (K == 4096 || K == 8192) && N % h.qf_r == 0) r = h.qf_r, ns = h.qf_n;
      else pf = h.qfp;
    }
    snprintf(nm, n, "qmvf%d_k%d_r%d_n%d_b%d", bits, K, r, ns, b);
    if (gi > 1) snprintf(nm + strlen(nm), n - strlen(nm), "_g%d", gi);
    if (pf) snprintf(nm + strlen(nm), n - strlen(nm), "_f%d", pf);
    tgs = (N + r * ns - 1) / (r * ns);
    thr = 32 * ns * gi;
  }
  // MLX's NAX quantized matmul (unflipped weights): C[M][N] = A[M][K] W^T; lda = A's row length (0 = K).
  void mm(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int lda = 0) {
    char name[48];
    // Decode-sized: inferd's qmv4 / qmv8 (2-row tiles; K % 512; contiguous rows) instead of MLX's 32-row tiles.
    // Decode-sized, compile-time K (refactor P19g, G5_QMVF=1): qmvf (kernels/linear/qmv_fast.metal), one weight read for
    // every row, row groups past 2 rows; ~2x qmv4's bandwidth on the small decode linears. Exact class (fp32 fma sums).
    static const bool use_qf = knob::i(KN::G5_QMVF);
    if (use_qf && lda == 0 && M <= fastr() && !W.flipped && !W.ldk && (W.bits == 4 || W.bits == 8) && W.N % 2 == 0 &&
        (W.K == 1536 || W.K == 4096 || W.K == 8192 || W.K == 12288 || W.K == 16384)) {
      int tgs, thr;
      qf_pick(name, sizeof name, W.bits, W.K, W.N, M, W.N <= 8192, tgs, thr);
      struct { int R, N; } qa{M, W.N};
      e.k(name).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, C).args(5, qa);
      e.groups(S3(tgs), S3(thr));
      return;
    }
    static const bool use_qmv = !knob::present(KN::G5_NO_QMV);
    // (qmvt4's 8-row tiles were slower at 8 rows: 26.3 vs 23.3 ms per 8-layer step, 20 Nov.)
    if (use_qmv && lda == 0 && M <= 8 && W.K % 512 == 0 && (W.bits == 4 || W.bits == 8)) {
      const int R = M <= 1 ? 1 : 2;
      snprintf(name, sizeof name, "qmv%d_r%d_m0", W.bits, R);
      G5Gemm ga{M, W.N, W.K, 0};
      e.k(name).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, C).args(5, ga);
      e.groups(S3((M + R - 1) / R, (W.N + 7) / 8), S3(64));
      return;
    }
    // QA8 (inferd's int8-activation prefill GEMM on the packed 4-bit weights, kernels/linear/qa8.metal; 1.6x MLX's bf16 qmm
    // on the Studio at 2,048 rows): an APPROXIMATION (activations rounded to int8 per 64-group), opt-in with G5_QA8=1;
    // steps of >= qa8_min rows when the scratch is reserved (G5Engine).
    if (qa8_cap_rows && M >= qa8_min && M <= qa8_cap_rows && lda == 0 && W.bits == 4 && W.K % 256 == 0 &&
        W.N % 32 == 0 && W.K <= qa8_cap_k) {
      struct { int M, K, lda; } qa{M, W.K, W.K};
      e.k("qa8_quant").buf(0, A).buf(1, qa8u).buf(2, qa8x).args(3, qa);
      e.threads(S3(W.K / 64 * 32, M), S3(256));
      const int WM = 4, WN = 2, BM = 32 * WM, BN = 32 * WN, tm = (M + BM - 1) / BM, tn = (W.N + BN - 1) / BN;
      struct { int M, N, K; uint32_t xr; int tiles_x; } ga{M, W.N, W.K, 0u, tm};
      snprintf(name, sizeof name, "qa8_%dx%d_m0_rf0", WM, WN);
      e.k(name).buf(0, qa8u).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, qa8x).buf(5, C).args(6, ga);
      e.groups(S3(tn, tm), S3(32 * WM * WN));
      return;
    }
    const int bm = M <= 32 ? 32 : 64;
    snprintf(name, sizeof name, "mlx_qmm_b%d_bm%d_al%s", W.bits, bm, W.N % 64 == 0 ? "true" : "false");
    int zero = 0;
    e.k(g.pso_fc(name, {{40, false}})).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, C).args(5, W.K).args(6, W.N).args(7, M);
    if (Enc::prof) {  // PROF_KERNELS only: name the shape (N x K, rows) so each projection gets its own table row
      char b[40];
      snprintf(b, sizeof b, " [%dx%d M%d]", W.N, W.K, M);
      e.pname += b;
    }
    e.args(8, lda).args(11, zero);
    e.groups(S3((W.N + 63) / 64, (M + bm - 1) / bm), S3(128));
  }
  BufRef buf(size_t bytes) { return BufRef(g.alloc(std::max<size_t>(bytes, 16))); }
  BufRef qa8u, qa8x;
  int qa8_cap_rows = 0, qa8_cap_k = 0, qa8_min = knob::i(KN::G5_QA8_MIN);
  void qa8_reserve(int rows, int kmax) {  // once, up front (no allocation inside a step)
    // Exact by default (user rule, 20 Nov): int8 activations are an approximation, opt-in with G5_QA8=1.
    if (!knob::set(KN::G5_QA8) || !atoi(knob::raw(KN::G5_QA8))) return;
    if (rows < qa8_min) return;
    qa8u = buf((size_t)rows * kmax);
    qa8x = buf((size_t)rows * (kmax / 64) * 8);
    qa8_cap_rows = rows, qa8_cap_k = kmax;
  }
  // The command buffer is autoreleased and retains every buffer bound to it: without a pool per run the streamed
  // layers' weights were never freed (RSS 139 GiB at layer ~40, 20 Nov).
  // G5_PROF=1: wall time per run() label (each run commits and waits), printed by prof_dump().
  std::map<std::string, std::pair<double, long>> prof;
  const char* prof_label = "other";
  static double wall() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  void prof_dump(const char* tag) {
    double tot = 0;
    for (auto& [k, v] : prof) tot += v.first;
    fprintf(stderr, "prof %s: total %.1f ms:", tag, tot * 1e3);
    for (auto& [k, v] : prof) fprintf(stderr, " %s %.1f ms (%ld)", k.c_str(), v.first * 1e3, v.second);
    fprintf(stderr, "\n");
    prof.clear();
  }
  bool async_runs = false;  // commit without waiting (a later run's wait covers it: one queue runs in order)
  // open_enc (G5Engine's pipelined decode, refactor P19d): run() encodes into this caller-owned encoder, so a whole
  // step is one command buffer that the caller commits.
  Enc* open_enc = nullptr;
  // P19u: G5_CONC (or G5_BDSK=2) puts steps on a concurrent encoder with a barrier after every dispatch (serial order),
  // so a dispatch made with autobar off (g5b_sk2) may overlap the next one.
  static bool conc_enc() { static const bool c = knob::i(KN::G5_CONC) || knob::i(KN::G5_BDSK) == 2; return c; }
  // G5_PF_PHASES (G5Engine sets this per step): prefill-sized steps on the concurrent encoder, decode steps unchanged.
  bool pf_conc = false;
  void run(const std::function<void(Enc&)>& f) {
    if (open_enc) { f(*open_enc); return; }
    static const bool profiling = knob::on(KN::G5_PROF);
    const double t0 = profiling ? wall() : 0;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb, conc_enc() || pf_conc);
      f(e);
      e.end();
      [cb commit];
      if (async_runs && !profiling) return;
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "glm5f: GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
    }
    if (profiling) { auto& p = prof[prof_label]; p.first += wall() - t0; p.second++; }
  }

  // Logits of the last token of `toks` (V floats). G5_LAYERS=n stops after n layers (debug).
  // Last-token logits (V floats) of every sequence (all of length T). Layer-major: each layer is loaded once, run
  // over every sequence, then freed. G5_LAYERS=n stops after n layers (debug; the head still runs).
  std::vector<std::vector<float>> forward_all(const std::vector<std::vector<int>>& seqs) {
    const int NS = (int)seqs.size();
    const int T = (int)seqs[0].size();
    if (T > 8192) { fprintf(stderr, "glm5f first light: T <= 8192\n"); exit(1); }
    const bool dsa = T > idx_topk;  // the reference's indexer bypass: total length <= index_topk -> dense
    const int NP = T / 4;
    const int C = Hl * Dl, nl = knob::i(KN::G5_LAYERS, L);
    std::vector<BufRef> Xs(NS);
    BufRef X;
    BufRef e0 = buf((size_t)T * D * 2), xc = buf((size_t)T * D * 2),
           xn = buf((size_t)T * D * 2), r = buf((size_t)T * D * 2), post = buf((size_t)T * 16), comb = buf((size_t)T * 64);
    // KDA scratch
    BufRef qkv = buf((size_t)3 * T * C * 2), conv = buf((size_t)3 * T * C * 2), fa = buf((size_t)T * Dl * 2),
           ga = buf((size_t)T * Dl * 2), bb = buf((size_t)T * Hl * 2), fb = buf((size_t)T * C * 2), gbuf = buf((size_t)T * C * 2),
           gf = buf((size_t)T * C * 4), beta = buf((size_t)T * Hl * 4), yk = buf((size_t)T * C * 2), yn = buf((size_t)T * C * 2),
           state = buf((size_t)Hl * Dl * Dl * 4);
    // MLA scratch
    BufRef qa = buf((size_t)T * qlora * 2), qan = buf((size_t)T * qlora * 2), qb = buf((size_t)T * Hm * dqk * 2),
           kva = buf((size_t)T * kvlora * 2), lat = buf((size_t)T * kvlora * 2), qlat = buf((size_t)Hm * T * kvlora * 2),
           olat = buf((size_t)Hm * T * kvlora * 2), oh = buf((size_t)Hm * T * dv * 2), orows = buf((size_t)T * Hm * dv * 2),
           iqb = buf((size_t)T * 4096 * 2), ikr = buf((size_t)T * 128 * 2), ikn = buf((size_t)T * 128 * 2),
           igs = buf((size_t)T * 128 * 2), ipool = buf((size_t)(NP + 1) * 128 * 2), iwb = buf((size_t)T * 32 * 2),
           isel = buf((size_t)T * (NP + 1));
    // MLP / MoE scratch
    const int I = std::max(inter, moe_inter);
    BufRef gt = buf((size_t)T * I * 2), up = buf((size_t)T * I * 2), act = buf((size_t)T * I * 2), sh = buf((size_t)T * D * 2),
           acc = buf((size_t)T * D * 4), ridx = buf((size_t)T * topk * 4), rw = buf((size_t)T * topk * 4),
           xg = buf((size_t)T * topk * D * 2), yg = buf((size_t)T * topk * D * 2), rows = buf((size_t)T * topk * 4),
           wts = buf((size_t)T * topk * 4), gg = buf((size_t)T * topk * moe_inter * 2), ug = buf((size_t)T * topk * moe_inter * 2),
           ag = buf((size_t)T * topk * moe_inter * 2);
    auto rmsnorm = [&](Enc& e, const BufRef& in, const BufRef& w, const BufRef& out, int rows_, int Dn, int stride) {
      G5Args a{rows_, Dn, 0, 0, stride, eps};
      e.k("g5_rmsnorm").buf(0, in).buf(1, w).buf(2, out).args(3, a);
      e.groups(S3(rows_), S3(256));
    };
    auto hc_pre = [&](Enc& e, const BufRef& fn, const BufRef& base, const BufRef& sc) {
      G5Args a{T, D, 0, sinkhorn, 0, eps};
      e.k("g5_hc_pre").buf(0, X).buf(1, fn).buf(2, base).buf(3, sc).buf(4, xc).buf(5, post).buf(6, comb).args(7, a);
      e.groups(S3(T), S3(256));
    };
    auto hc_expand = [&](Enc& e) {
      G5Args a{T, D, 0, 0, 0, 0};
      e.k("g5_hc_expand").buf(0, X).buf(1, r).buf(2, post).buf(3, comb).args(4, a);
      e.threads(S3(D, T), S3(256));
    };
    auto mlp = [&](Enc& e, const Layer& y, const BufRef& in, const BufRef& out, int M) {
      mm(e, in, y.gate.q, gt, M);
      mm(e, in, y.up.q, up, M);
      G5Args a{M, y.gate.q.N, 0, 0, 0, limit};
      e.k("g5_swiglu").buf(0, gt).buf(1, up).buf(2, act).args(3, a);
      e.threads(S3(y.gate.q.N, M), S3(256));
      mm(e, act, y.down.q, out, M);
    };
    for (int sb = 0; sb < NS; sb++) {
    BufRef tk = buf(T * 4);
    memcpy(tk.ptr<int>(), seqs[sb].data(), T * 4);
    X = Xs[sb] = buf((size_t)T * 4 * D * 2);
    run([&](Enc& e) {
      EmbedArgs ea{D};
      char nm[16];
      snprintf(nm, sizeof nm, "embed%d", embed.q.bits);
      e.k(nm).buf(0, tk).buf(1, embed.q.wq).buf(2, embed.q.s).buf(3, embed.q.b).buf(4, e0).args(5, ea);
      e.threads(S3(D, T), S3(256));
      G5Args a{T, D, 0, 0, 0, 0};
      e.k("g5_tile4").buf(0, e0).buf(1, X).args(2, a);
      e.threads(S3(D, T), S3(256));
    });
    }
    for (int li = 0; li < nl; li++) {
      static G5Arena arena;
      if (!arena.b) { arena.cap = (size_t)8 << 30; arena.b = g.alloc(arena.cap); }
      arena.off = 0;
      g5_arena = &arena;
      Layer y = load_layer(li);
      g5_arena = nullptr;
      for (int sb = 0; sb < NS; sb++) {
      X = Xs[sb];
      run([&](Enc& e) {
        hc_pre(e, y.ahc_fn, y.ahc_base, y.ahc_scale);
        rmsnorm(e, xc, y.in_norm, xn, T, D, D);
        if (y.linear) {
          for (int p = 0; p < 3; p++) mm(e, xn, (p == 0 ? y.q : p == 1 ? y.k : y.v).q, qkv.at((size_t)p * T * C * 2), T);
          mm(e, xn, y.fa.q, fa, T);
          mm(e, xn, y.ga.q, ga, T);
          mm(e, xn, y.b.q, bb, T);
          G5Args ca{T, C, Hl, 0, 0, 0};
          e.k("g5_conv_silu").buf(0, qkv).buf(1, y.conv_w).buf(2, conv).args(3, ca);
          e.threads(S3(C, T, 3), S3(256));
          e.k("g5_qk_l2").buf(0, conv).args(1, ca);
          e.groups(S3(Hl, T, 2), S3(32));
          mm(e, fa, y.fb.q, fb, T);
          mm(e, ga, y.gb.q, gbuf, T);
          G5Args ga_{T, C, Hl, 0, 0, lower};
          e.k("g5_kda_gates").buf(0, fb).buf(1, y.A_log).buf(2, y.dt_bias).buf(3, gf).buf(4, bb).buf(5, beta).args(6, ga_);
          e.threads(S3(C, T), S3(256));
          e.k("g5_kda").buf(0, conv).buf(1, gf).buf(2, beta).buf(3, yk).buf(4, state).args(5, ca);
          e.threads(S3(32, Dl, Hl), S3(32, 4, 1));
          G5Args na{T, C, Hl, 0, 0, eps};
          e.k("g5_onorm").buf(0, yk).buf(1, gbuf).buf(2, y.onorm).buf(3, yn).args(4, na);
          e.groups(S3(Hl, T), S3(32));
          mm(e, yn, y.o.q, r, T);
        } else {
          mm(e, xn, y.q_a.q, qa, T);
          rmsnorm(e, qa, y.q_a_norm, qan, T, qlora, qlora);
          mm(e, qan, y.q_b.q, qb, T);
          mm(e, xn, y.kv_a.q, kva, T);
          rmsnorm(e, kva, y.kv_a_norm, lat, T, kvlora, kvlora);
          for (int h = 0; h < Hm; h++)  // embed_q per head: q_nope_h [T][dqk] (row stride Hm*dqk) -> [T][512]
            mm(e, qb.at((size_t)h * dqk * 2), y.eq.at(h), qlat.at((size_t)h * T * kvlora * 2), T, Hm * dqk);
          if (dsa) {  // Glm5NextIndexer: top 512 complete windows of 4 keys per query (+ the partial window)
            mm(e, qan, y.iq.q, iqb, T);
            mm(e, xn, y.ik.q, ikr, T);
            e.k("g5_layernorm128").buf(0, ikr).buf(1, y.ik_w).buf(2, y.ik_b).buf(3, ikn);
            e.groups(S3(T), S3(32));
            G5Args ga{T, D, 128, 0, 0, 0};
            e.k(g5_mm_raw_k(D)).buf(0, xn).buf(1, y.igate).buf(2, igs).args(3, ga);
            e.groups(S3(128 / g5_mm_raw_nj(D), T), S3(32));
            G5Args pa{T, 128, 0, NP, 0, 0};
            e.k("g5_pool").buf(0, ikn).buf(1, igs).buf(2, y.iape).buf(3, ipool).args(4, pa);
            e.threads(S3(128, NP), S3(128));
            mm(e, xn, y.iw.q, iwb, T);
            G5Args sa{T, 0, 0, NP, 0, 1.f / std::sqrt(32.f) / std::sqrt(128.f)};
            e.k("g5_idx_select").buf(0, iqb).buf(1, ipool).buf(2, iwb).buf(3, isel).args(4, sa);
            e.groups(S3(T), S3(256));
          }
          G5Args aa{T, kvlora, Hm, dsa ? NP : 0, 0, 1.f / std::sqrt((float)dqk)};
          e.k("g5_mla_attn").buf(0, qlat).buf(1, lat).buf(2, olat).args(3, aa).buf(4, isel);
          e.groups(S3(T, Hm), S3(256));
          for (int h = 0; h < Hm; h++)  // unembed_out per head: [T][512] -> [T][dv]
            mm(e, olat.at((size_t)h * T * kvlora * 2), y.uo.at(h), oh.at((size_t)h * T * dv * 2), T);
          G5Args ta{T, dv, Hm, 0, 0, 0};
          e.k("g5_heads_to_rows").buf(0, oh).buf(1, orows).args(2, ta);
          e.threads(S3(dv, T, Hm), S3(256));
          mm(e, orows, y.o_mla.q, r, T);
        }
        hc_expand(e);
        hc_pre(e, y.fhc_fn, y.fhc_base, y.fhc_scale);
        rmsnorm(e, xc, y.post_norm, xn, T, D, D);
        if (!y.moe) {
          mlp(e, y, xn, r, T);
          hc_expand(e);
        } else {
          G5Args ra{T, D, topk, E, 0, scale_r};
          e.k("g5_router").buf(0, xn).buf(1, y.router).buf(2, y.ebias).buf(3, ridx).buf(4, rw).args(5, ra);
          e.groups(S3(T), S3(256));
          mlp(e, y, xn, sh, T);  // shared expert
        }
      });
      if (!y.moe) continue;
      // Routed experts: group (row, weight) by expert on the host, then gather / 3 GEMMs / weighted scatter per expert.
      std::vector<std::vector<std::pair<int, float>>> by(E);
      for (int t = 0; t < T; t++)
        for (int k = 0; k < topk; k++) by[ridx.ptr<int>()[t * topk + k]].push_back({t, rw.ptr<float>()[t * topk + k]});
      run([&](Enc& e) {
        G5Args za{0, 0, 0, T * D, 0, 0};
        e.k("g5_zero_f32").buf(0, acc).args(1, za);
        e.threads(S3(T * D), S3(256));
        size_t off = 0;
        for (int x = 0; x < E; x++) {
          const int n = (int)by[x].size();
          if (!n) continue;
          for (int i = 0; i < n; i++) { rows.ptr<int>()[off + i] = by[x][i].first; wts.ptr<float>()[off + i] = by[x][i].second; }
          BufRef rr = rows.at(off * 4), ww = wts.at(off * 4), xx = xg.at(off * D * 2), yy = yg.at(off * D * 2);
          BufRef g1 = gg.at(off * moe_inter * 2), u1 = ug.at(off * moe_inter * 2), a1 = ag.at(off * moe_inter * 2);
          G5Args ga{n, D, 0, 0, 0, 0};
          e.k("g5_gather").buf(0, xn).buf(1, rr).buf(2, xx).args(3, ga);
          e.threads(S3(D, n), S3(256));
          mm(e, xx, y.sw_gate.at(x), g1, n);
          mm(e, xx, y.sw_up.at(x), u1, n);
          G5Args sa{n, moe_inter, 0, 0, 0, limit};
          e.k("g5_swiglu").buf(0, g1).buf(1, u1).buf(2, a1).args(3, sa);
          e.threads(S3(moe_inter, n), S3(256));
          mm(e, a1, y.sw_down.at(x), yy, n);
          e.k("g5_scatter").buf(0, yy).buf(1, rr).buf(2, ww).buf(3, acc).args(4, ga);
          e.threads(S3(D, n), S3(256));
          off += n;
        }
        G5Args oa{T, D, 0, 0, 0, 0};
        e.k("g5_moe_out").buf(0, acc).buf(1, sh).buf(2, r).args(3, oa);
        e.threads(S3(D, T), S3(256));
        hc_expand(e);
      });
      }
      // G5_DUMP=dir: every sequence's last-token streams [4][D] (bf16) after each layer, for per-layer comparison.
      if (const char* dd = knob::raw(KN::G5_DUMP))
        for (int sb = 0; sb < NS; sb++) {
          char fn[512];
          snprintf(fn, sizeof fn, "%s/eng_L%02d_s%d.bin", dd, li, sb);
          if (FILE* f = fopen(fn, "wb")) { fwrite(Xs[sb].ptr<char>() + (size_t)(T - 1) * 4 * D * 2, 2, (size_t)4 * D, f); fclose(f); }
        }
    }
    // Head per sequence: mean of the streams, final norm, lm_head on the last row.
    std::vector<std::vector<float>> outs;
    for (int sb = 0; sb < NS; sb++) {
    X = Xs[sb];
    BufRef hm = buf((size_t)T * D * 2), hn = buf((size_t)D * 2), lg = buf((size_t)V * 2);
    run([&](Enc& e) {
      G5Args a{T, D, 0, 0, 0, 0};
      e.k("g5_mean4").buf(0, X).buf(1, hm).args(2, a);
      e.threads(S3(D, T), S3(256));
      rmsnorm(e, hm.at((size_t)(T - 1) * D * 2), final_norm, hn, 1, D, D);
      mm(e, hn, lm_head.q, lg, 1);
    });
    std::vector<float> out(V);
    for (int i = 0; i < V; i++) {
      uint32_t u = (uint32_t)lg.ptr<uint16_t>()[i] << 16;
      memcpy(&out[i], &u, 4);
    }
    outs.push_back(std::move(out));
    }
    return outs;
  }
};

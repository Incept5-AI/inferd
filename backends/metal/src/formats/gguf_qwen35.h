// A llama.cpp `qwen35` GGUF (Qwen3.5 / 3.6 / 3.8 dense) as the canonical MLX checkpoint the Qwen35 loaders read
// (loaders lane, slice 4b, 28 Nov). Undoes llama.cpp's conversion (convert_hf_to_gguf / conversion/qwen.py, MIT, read
// for reference) tensor by tensor, so the result is mlx_vlm's bf16 view of the same model up to the GGUF quantisation:
//   names     blk.L.attn_qkv / attn_gate / ssm_alpha / ssm_beta / ssm_out / ssm_conv1d / ssm_a / ssm_dt.bias / ssm_norm,
//             attn_q / attn_k / attn_v / attn_output / attn_q_norm / attn_k_norm, attn_norm, post_attention_norm,
//             ffn_gate / ffn_up / ffn_down, token_embd, output, output_norm -> language_model.model.* (MLX spelling)
//   V heads   llama.cpp reorders the linear-attention V heads from grouped by K head [k][r][d] to tiled [r][k][d]
//             (in_proj_qkv's V rows, in_proj_z rows, in_proj_a / b rows, A_log, dt_bias, conv1d's V channels,
//             out_proj's columns): inverted here
//   A_log     stored as ssm_a = -exp(A_log) in F32: A_log = log(-a) (fp32), then bf16
//   norms     stored +1 already (as mlx_lm's sanitize) in F32 widened from bf16: back to bf16 exactly
//   conv1d    stored squeezed [C, k]: presented as MLX's [C, k, 1]
//   config    synthesised from the GGUF metadata (qwen35.*) as config.json's text_config
//   MTP       block_count includes the nextn layer(s) (blk.64 on the 27B): not served (num_hidden_layers excludes them)
// Every tensor is presented as BF16: block-quantised ones are dequantised (gguf.h, == gguf-py) and rounded once to
// bf16, so the engine's bf16 path, or LOAD_QUANT's re-quantisation on top (ConvertedSource), serves them. Host-only.
#pragma once
#include <cmath>
#include <memory>
#include "gguf.h"

namespace formats {

struct GgufQwen35Source : TensorSource {
  enum class Perm : uint8_t { None, VRowsQkv, VRows, VRows1, VCols, VConv, ALog, VVec };
  struct Map { std::string src; Perm perm; };
  std::unique_ptr<GgufSource> g;
  std::map<std::string, Map> m;  // canonical name -> GGUF tensor + transform
  int nk = 0, nv = 0, dk = 0, dv = 0, layers = 0, interval = 0;

  [[noreturn]] void bad(const std::string& w) const { fprintf(stderr, "GGUF %s: %s\n", dir.c_str(), w.c_str()); exit(1); }
  int64_t meta(const std::string& k) const {
    if (!g->cfg.has(k)) bad("metadata " + k + " missing");
    return g->cfg[k].i64();
  }

  explicit GgufQwen35Source(std::unique_ptr<GgufSource> src) : g(std::move(src)) {
    dir = g->dir;
    if (g->cfg["general.architecture"].s != "qwen35") bad("general.architecture is " + g->cfg["general.architecture"].s + ", not qwen35");
    const std::string a = "qwen35.";
    const int blocks = (int)meta(a + "block_count"), nextn = g->cfg.has(a + "nextn_predict_layers") ? (int)meta(a + "nextn_predict_layers") : 0;
    layers = blocks - nextn;
    interval = (int)meta(a + "full_attention_interval");
    nk = (int)meta(a + "ssm.group_count");
    nv = (int)meta(a + "ssm.time_step_rank");
    dk = (int)meta(a + "ssm.state_size");
    dv = (int)(meta(a + "ssm.inner_size") / std::max(nv, 1));
    const int hd = (int)meta(a + "attention.key_length");
    if (layers < 1 || interval < 1 || nk < 1 || nv % nk || dv < 1) bad("qwen35 geometry");
    // config.json (text_config) for Qwen35Config, from the metadata
    auto num = [](double x) { json::Value v; v.type = json::Value::Num; v.n = x; if (x == std::floor(x) && std::fabs(x) < 9e18) { v.ll = (long long)x; v.exact = true; } return v; };
    auto str = [](const std::string& s) { json::Value v; v.type = json::Value::Str; v.s = s; return v; };
    json::Value tc, rp;
    tc.type = rp.type = json::Value::Obj;
    tc.o["model_type"] = str("qwen3_5_text");
    tc.o["hidden_size"] = num((double)meta(a + "embedding_length"));
    tc.o["intermediate_size"] = num((double)meta(a + "feed_forward_length"));
    tc.o["num_hidden_layers"] = num(layers);
    tc.o["num_attention_heads"] = num((double)meta(a + "attention.head_count"));
    tc.o["num_key_value_heads"] = num((double)meta(a + "attention.head_count_kv"));
    tc.o["head_dim"] = num(hd);
    tc.o["full_attention_interval"] = num(interval);
    tc.o["linear_num_key_heads"] = num(nk);
    tc.o["linear_num_value_heads"] = num(nv);
    tc.o["linear_key_head_dim"] = num(dk);
    tc.o["linear_value_head_dim"] = num(dv);
    tc.o["linear_conv_kernel_dim"] = num((double)meta(a + "ssm.conv_kernel"));
    tc.o["rms_norm_eps"] = num(g->cfg[a + "attention.layer_norm_rms_epsilon"].n);
    tc.o["tie_word_embeddings"] = json::Value();
    tc.o["tie_word_embeddings"].type = json::Value::Bool;
    tc.o["tie_word_embeddings"].b = !g->t.count("output.weight");
    rp.o["rope_theta"] = num(g->cfg[a + "rope.freq_base"].n);
    rp.o["partial_rotary_factor"] = num((double)meta(a + "rope.dimension_count") / hd);
    tc.o["rope_parameters"] = rp;
    if (!g->t.count("token_embd.weight")) bad("token_embd.weight missing");
    tc.o["vocab_size"] = num((double)g->t.at("token_embd.weight").shape[0]);
    cfg.type = json::Value::Obj;
    cfg.o["model_type"] = str("qwen3_5");
    cfg.o["text_config"] = tc;
    cfg.o["tie_word_embeddings"] = tc.o["tie_word_embeddings"];
    // the tensor map
    const std::string P = "language_model.model.";
    auto put = [&](const std::string& c, const std::string& s, Perm p) {
      auto it = g->t.find(s);
      if (it == g->t.end()) bad("tensor " + s + " missing");
      TensorInfo ti = it->second;
      ti.dtype = "BF16";
      size_t n = 1;
      for (auto d : ti.shape) n *= (size_t)d;
      ti.nbytes = n * 2;
      if (p == Perm::VConv) ti.shape = {ti.shape[0], ti.shape[1], 1};
      ti.fd = -1 - (int)m.size();
      t[c] = ti;
      m[c] = {s, p};
    };
    put(P + "embed_tokens.weight", "token_embd.weight", Perm::None);
    put(P + "norm.weight", "output_norm.weight", Perm::None);
    if (g->t.count("output.weight")) put("language_model.lm_head.weight", "output.weight", Perm::None);
    for (int l = 0; l < layers; l++) {
      const std::string b = "blk." + std::to_string(l) + ".", c = P + "layers." + std::to_string(l) + ".";
      put(c + "input_layernorm.weight", b + "attn_norm.weight", Perm::None);
      put(c + "post_attention_layernorm.weight", b + "post_attention_norm.weight", Perm::None);
      put(c + "mlp.gate_proj.weight", b + "ffn_gate.weight", Perm::None);
      put(c + "mlp.up_proj.weight", b + "ffn_up.weight", Perm::None);
      put(c + "mlp.down_proj.weight", b + "ffn_down.weight", Perm::None);
      if ((l + 1) % interval) {  // linear attention (Gated DeltaNet)
        const std::string la = c + "linear_attn.";
        put(la + "in_proj_qkv.weight", b + "attn_qkv.weight", Perm::VRowsQkv);
        put(la + "in_proj_z.weight", b + "attn_gate.weight", Perm::VRows);
        put(la + "in_proj_a.weight", b + "ssm_alpha.weight", Perm::VRows1);
        put(la + "in_proj_b.weight", b + "ssm_beta.weight", Perm::VRows1);
        put(la + "out_proj.weight", b + "ssm_out.weight", Perm::VCols);
        put(la + "conv1d.weight", b + "ssm_conv1d.weight", Perm::VConv);
        put(la + "A_log", b + "ssm_a", Perm::ALog);
        put(la + "dt_bias", b + "ssm_dt.bias", Perm::VVec);
        put(la + "norm.weight", b + "ssm_norm.weight", Perm::None);
      } else {
        const std::string sa = c + "self_attn.";
        put(sa + "q_proj.weight", b + "attn_q.weight", Perm::None);
        put(sa + "k_proj.weight", b + "attn_k.weight", Perm::None);
        put(sa + "v_proj.weight", b + "attn_v.weight", Perm::None);
        put(sa + "o_proj.weight", b + "attn_output.weight", Perm::None);
        put(sa + "q_norm.weight", b + "attn_q_norm.weight", Perm::None);
        put(sa + "k_norm.weight", b + "attn_k_norm.weight", Perm::None);
      }
    }
  }

  // tiled index -> grouped index of one V-head unit: llama.cpp wrote grouped [k][r][d] as tiled [r][k][d]
  int64_t grouped_of_tiled(int64_t i, int64_t d) const {
    const int64_t r = nv / nk, unit = i / d, off = i % d, rr = unit / nk, kk = unit % nk;
    return (kk * r + rr) * d + off;
  }

  void read(const TensorInfo& ti, void* dst) const override {
    const auto& [c, mp] = *std::find_if(m.begin(), m.end(), [&](auto& e) { return t.at(e.first).fd == ti.fd; });
    (void)c;
    const TensorInfo& src = g->t.at(mp.src);
    const int64_t K = src.shape.back();
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < src.shape.size(); i++) rows *= src.shape[i];
    uint16_t* o = (uint16_t*)dst;
    if (mp.perm == Perm::None) {  // in row chunks: no whole-tensor fp32 copy (the embedding is 1.3 G values)
      const int64_t chunk = std::max<int64_t>(1, (64 << 20) / std::max<int64_t>(K, 1));
      for (int64_t r0 = 0; r0 < rows; r0 += chunk) {
        const int64_t nr = std::min(chunk, rows - r0);
        auto f = g->dequant_rows(mp.src, r0, nr);
        to_bf16(f.data(), o + (size_t)r0 * K, f.size());
      }
      return;
    }
    auto f = g->dequant_rows(mp.src);
    std::vector<float> y(f.size());
    const int64_t vstart = (int64_t)2 * nk * dk;  // in_proj_qkv rows / conv channels before V: q, k
    switch (mp.perm) {
      case Perm::VRowsQkv: case Perm::VConv:
        for (int64_t r = 0; r < rows; r++) {
          const int64_t to = r < vstart ? r : vstart + grouped_of_tiled(r - vstart, dv);
          memcpy(&y[(size_t)to * K], &f[(size_t)r * K], (size_t)K * 4);
        }
        break;
      case Perm::VRows: case Perm::VRows1: {
        const int64_t d = mp.perm == Perm::VRows ? dv : 1;
        for (int64_t r = 0; r < rows; r++) memcpy(&y[(size_t)grouped_of_tiled(r, d) * K], &f[(size_t)r * K], (size_t)K * 4);
        break;
      }
      case Perm::VCols:
        for (int64_t r = 0; r < rows; r++)
          for (int64_t k = 0; k < K; k++) y[(size_t)r * K + grouped_of_tiled(k, dv)] = f[(size_t)r * K + k];
        break;
      case Perm::ALog: case Perm::VVec:
        for (int64_t i = 0; i < K; i++) {
          const float v = mp.perm == Perm::ALog ? std::log(-f[i]) : f[i];
          y[grouped_of_tiled(i, 1)] = v;
        }
        break;
      default: break;
    }
    to_bf16(y.data(), o, y.size());
  }
  static void to_bf16(const float* f, uint16_t* o, size_t n) {  // parallel; one rounding a value either way
    const size_t per = 1 << 20, nch = (n + per - 1) / per;
    dispatch_apply(nch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
      const size_t a = c * per, b = std::min(n, a + per);
      for (size_t i = a; i < b; i++) o[i] = f_bf16(f[i]);
    });
  }
  std::string id() const override { return g->id(); }
  std::string kind() const override { return "gguf-qwen35"; }
};

}  // namespace formats

// DeepSeek-V4.1-Flash (model_type deepseek_v41): configuration and checkpoint inventory (stage 1 of the port; the plan
// is in the dsv41 branch notes). The text model: 40 layers of compressed sparse attention (64 query heads over one
// shared 512-dim key that is also the value, a 128-token window, per-layer compression ratios 0/1/2 with KV and
// indexer state shared from source layers), 4-stream hyper-connections mixed by Sinkhorn, Engram n-gram tables on
// layers 1 and 14, and a 384-expert top-6 MoE (sqrtsoftplus routing) with one ungated shared expert. Checkpoints:
// oMLX's mixed MLX format (per-module mode/bits under omlx_deepseek_v41.quantized_modules: MXFP4 experts, MXFP8
// projections, affine 4-bit Engram tables), optionally expert-pruned (REAP: n_routed_experts < 384).
#pragma once
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>
#include "weights.h"

struct Dsv41Config {
  int vocab = 0, hidden = 0, layers = 0, heads = 0, kv_heads = 0, head_dim = 0, rope_dim = 0;
  int q_lora = 0, o_lora = 0, o_groups = 0, moe_inter = 0, experts = 0, shared = 0, topk = 0;
  int window = 0, idx_heads = 0, idx_dim = 0, idx_topk = 0, cand_src = -1, cand_topk_blocks = 0, cand_block = 0;
  int hc = 0, hc_iters = 0, mtp_layers = 0;
  float eps = 0, hc_eps = 0, routed_scale = 1, swiglu_limit = 0, rope_theta = 0, compress_rope_theta = 0;
  float yarn_factor = 1, yarn_beta_fast = 32, yarn_beta_slow = 1;
  int yarn_orig = 0;
  std::vector<int> ratio;           // compress_ratios per layer (0: window only, 1: every token, 2: token pairs)
  std::vector<int> kv_src, idx_src;  // per layer: the source layer whose compressed KV / indexer top-k it reads
  std::vector<int> engram_layers;
  std::vector<int64_t> engram_rows;
  int engram_ngram = 0, engram_vocab = 0, engram_heads = 0, engram_dim = 0, engram_pad = 0, engram_cvocab = 0;

  [[noreturn]] static void bad(const std::string& what) {
    fprintf(stderr, "deepseek_v41 config: %s\n", what.c_str());
    exit(1);
  }
  static bool is(const json::Value& c) {
    return c.has("model_type") && c["model_type"].type == json::Value::Str && c["model_type"].s == "deepseek_v41";
  }
  void parse(const json::Value& root) {
    const json::Value& c = root.has("text_config") ? root["text_config"] : root;
    auto I = [&](const char* k) -> int {
      if (!c.has(k)) bad(std::string("missing ") + k);
      return c[k].i();
    };
    auto F = [&](const char* k, float d) -> float { return c.has(k) ? (float)c[k].n : d; };
    vocab = I("vocab_size"); hidden = I("hidden_size"); layers = I("num_hidden_layers");
    heads = I("num_attention_heads"); kv_heads = I("num_key_value_heads"); head_dim = I("head_dim");
    rope_dim = I("qk_rope_head_dim"); q_lora = I("q_lora_rank"); o_lora = I("o_lora_rank"); o_groups = I("o_groups");
    moe_inter = I("moe_intermediate_size"); experts = I("n_routed_experts"); shared = I("n_shared_experts");
    topk = I("num_experts_per_tok"); window = I("sliding_window");
    idx_heads = I("index_n_heads"); idx_dim = I("index_head_dim"); idx_topk = I("index_topk");
    cand_src = c.has("candidate_source_layer_id") ? c["candidate_source_layer_id"].i() : -1;
    cand_topk_blocks = c.has("candidate_topk_blocks") ? c["candidate_topk_blocks"].i() : 0;
    cand_block = c.has("candidate_block_size") ? c["candidate_block_size"].i() : 0;
    hc = I("hc_mult"); hc_iters = I("hc_sinkhorn_iters"); hc_eps = F("hc_eps", 1e-6f);
    mtp_layers = c.has("num_nextn_predict_layers") ? c["num_nextn_predict_layers"].i() : 0;
    eps = F("rms_norm_eps", 1e-6f); routed_scale = F("routed_scaling_factor", 1.f); swiglu_limit = F("swiglu_limit", 0.f);
    rope_theta = F("rope_theta", 10000.f); compress_rope_theta = F("compress_rope_theta", rope_theta);
    if (c.has("rope_scaling") && c["rope_scaling"].type == json::Value::Obj) {
      const json::Value& r = c["rope_scaling"];
      yarn_factor = r.has("factor") ? (float)r["factor"].n : 1.f;
      yarn_beta_fast = r.has("beta_fast") ? (float)r["beta_fast"].n : 32.f;
      yarn_beta_slow = r.has("beta_slow") ? (float)r["beta_slow"].n : 1.f;
      yarn_orig = r.has("original_max_position_embeddings") ? r["original_max_position_embeddings"].i() : 0;
    }
    if (c.has("scoring_func") && c["scoring_func"].s != "sqrtsoftplus") bad("scoring_func " + c["scoring_func"].s);
    for (auto& v : c["compress_ratios"].a) ratio.push_back(v.i());
    if ((int)ratio.size() < layers) bad("compress_ratios shorter than num_hidden_layers");
    ratio.resize(layers);  // the tail belongs to the MTP layers
    // Each compressed layer reads the compressed KV (and the indexer's top-k) of the latest listed source layer at or
    // before it; a source must itself be compressed, at the same ratio as its readers.
    std::vector<int> ks, is_;
    for (auto& v : c["kv_source_layer_ids"].a) ks.push_back(v.i());
    for (auto& v : c["index_source_layer_ids"].a) is_.push_back(v.i());
    auto latest = [&](const std::vector<int>& src, int l) {
      int s = -1;
      for (int x : src)
        if (x <= l) s = x;
      return s;
    };
    kv_src.assign(layers, -1);
    idx_src.assign(layers, -1);
    for (int l = 0; l < layers; l++) {
      if (!ratio[l]) continue;
      kv_src[l] = latest(ks, l);
      idx_src[l] = latest(is_, l);
      if (kv_src[l] < 0 || idx_src[l] < 0) bad("layer " + std::to_string(l) + " is compressed but has no source layer");
      if (ratio[kv_src[l]] != ratio[l] || ratio[idx_src[l]] != ratio[l])
        bad("layer " + std::to_string(l) + " reads a source with another compression ratio");
    }
    for (auto& v : c["engram_layer_ids"].a) engram_layers.push_back(v.i());
    for (auto& v : c["engram_num_embeddings"].a) engram_rows.push_back(v.i64());
    if (engram_layers.size() != engram_rows.size()) bad("engram_layer_ids / engram_num_embeddings differ in length");
    engram_ngram = I("engram_max_ngram_size"); engram_vocab = I("engram_vocab_size"); engram_heads = I("engram_n_heads");
    engram_dim = I("engram_head_dim"); engram_pad = I("engram_pad_token_id");
    engram_cvocab = c.has("engram_compressed_vocab_size") ? c["engram_compressed_vocab_size"].i() : 0;
    if (kv_heads != 1) bad("expected one shared KV head");
    if (hidden % 64 || moe_inter % 32 || head_dim != 512 || rope_dim > head_dim) bad("unexpected dimensions");
  }
};

// Per-module quantization of an oMLX checkpoint: omlx_deepseek_v41.quantized_modules maps module prefixes to
// {mode: mxfp4 | mxfp8 | affine, bits, group_size}; modules not listed are unquantized (bf16 / f32).
struct Dsv41Quant {
  struct Q { std::string mode = "none"; int bits = 16, group = 0; };
  std::map<std::string, Q> mods;
  void parse(const json::Value& root) {
    if (!root.has("omlx_deepseek_v41")) return;
    const json::Value& o = root["omlx_deepseek_v41"];
    if (!o.has("quantized_modules")) return;
    for (auto& [k, v] : o["quantized_modules"].o) {
      Q q;
      q.mode = v.has("mode") ? v["mode"].s : "affine";
      q.bits = v.has("bits") ? v["bits"].i() : 4;
      q.group = v.has("group_size") ? v["group_size"].i() : (q.mode == "affine" ? 64 : 32);
      mods[k] = q;
    }
  }
  Q of(const std::string& prefix) const {
    auto it = mods.find(prefix);
    return it == mods.end() ? Q{} : it->second;
  }
};

// Every tensor of the checkpoint sorted into a family, so a load can prove it consumed (or deliberately skipped)
// each one: "<family> <mode>/<bits> x count".
struct Dsv41Inventory {
  std::map<std::string, std::vector<std::string>> fam;
  std::vector<std::string> unknown;
  static std::string family(const std::string& k) {
    static const std::regex num(R"(\.(\d+)\.)");
    std::string f = std::regex_replace(k, num, ".N.");
    return f;
  }
  void build(const Checkpoint& ck) {
    for (auto& [k, ti] : ck.t) fam[family(k)].push_back(k);
  }
  void print(const Checkpoint& ck, const Dsv41Quant& q) const {
    for (auto& [f, ks] : fam) {
      const TensorInfo& ti = ck.info(ks[0]);
      std::string shp;
      for (auto d : ti.shape) shp += (shp.empty() ? "" : "x") + std::to_string(d);
      std::string mod = ks[0].substr(0, ks[0].rfind('.'));
      const auto qq = q.of(mod);
      printf("%-72s %5zu  %-5s [%s]  %s/%d\n", f.c_str(), ks.size(), ti.dtype.c_str(), shp.c_str(), qq.mode.c_str(), qq.bits);
    }
  }
};

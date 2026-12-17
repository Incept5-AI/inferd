// A llama.cpp `qwen4exp` GGUF (Qwen4-35B-A3B; Qwen3.8-Flash-Next shares the architecture) as the canonical MLX
// checkpoint the Qwen4 loaders read (mlx-lm PR 2141's sanitize; 4 Dec 2026). Undoes llama.cpp's conversion
// (conversion/qwen4exp.py + qwen.py's _LinearAttentionVReorderBase / Qwen3NextModel, MIT, read for reference):
//   names     token_embd / output / output_hc_{norm,down,up} -> model.embed_tokens / lm_head / model.hyper_connection_mixer;
//             blk.L.hc_{attn,ffn}_{norm,down_inject|down+inject,up} -> {attn,mlp}_hyper_connection.{hc_norm,
//             input_mix_weight_down (down rows then the hc inject rows, as mlx-lm merges block_inject_weight),
//             input_mix_weight_up}; attn_qkv_gate | attn_qkv + attn_gate -> linear_attn.in_proj_qkv / in_proj_z;
//             ssm_beta_alpha | ssm_beta + ssm_alpha -> in_proj_b / in_proj_a; ssm_out, ssm_conv1d, ssm_a, ssm_dt.bias,
//             ssm_norm; attn_q / k / v / output, attn_q_norm / k_norm; indexer.q_proj + k_proj -> indexer.index_qk_proj
//             (q rows first); indexer.q_norm / k_norm -> q_layernorm / k_layernorm; ffn_gate_inp -> mlp.gate (router, kept
//             bf16); ffn_gate_inp_shexp [H] -> mlp.shared_expert_gate [1, H]; ffn_{gate,up,down}_shexp ->
//             mlp.shared_expert.*; ffn_{gate,up,down}_exps [E, N, K] -> mlp.switch_mlp.*; ple_{conv1d,key,value,
//             norm_conv,norm_key,norm_query} -> ple.*; per_layer_token_embd [sum(rows_h), d] -> ple.ple_embedding.
//             ngram_embedding.h [rows_h, d] split at ple.head_offsets; the MTP block (blk.<num_hidden_layers>, the
//             nextn_predict_layers block: a full-attention QSA layer whatever its index) -> mtp.layers.0.* with the trunk's
//             names, nextn.eh_proj [H, 2H] -> mtp.fc_embedding (columns [0, H)) | mtp.fc_hidden (columns [H, 2H)),
//             nextn.enorm / hnorm -> mtp.pre_fc_norm_embedding / hidden (stored + 1 like every norm: - 1 here, as Qwen's
//             folders hold them and the MTP drafter applies 1 + w), nextn.hc_head_{norm,down,up} -> mtp.hyper_connection_
//             mixer.* (mapping as spark-a7's Spark converter, conv_gguf_q4.py, 5 Dec 2026)
//   V heads   the linear-attention V heads reordered grouped [k][r][d] -> tiled [r][k][d] by llama.cpp: inverted (as qwen35)
//   A_log     stored as ssm_a = -exp(A_log): A_log = log(-a)
//   norms     every *norm.weight but linear_attn.norm is stored + 1 (from HF's zero-centred gammas), which is exactly what
//             mlx-lm's sanitize stores too (checked against Qwen/Qwen4-35B-A3B + mlx-community, 4 Dec): copied as is
//   conv1d    stored squeezed [C, k]: presented as MLX's [C, k, 1]
//   config    synthesised from the GGUF metadata (qwen4exp.*) as config.json's text_config (model_type qwen4_moe)
// Every tensor is presented as BF16 (block-quantised ones dequantised by gguf.h, == gguf-py), and bits_for() gives each
// linear the precision class of its GGUF type (>= 5-bit types, F16/BF16/F32 -> 8; 4-bit-and-below types -> 4) so
// ConvertedSource re-quantises it to MLX affine at that width, group 64, instead of flattening the mix. Host-only.
#pragma once
#include <cmath>
#include <memory>
#include <regex>
#include <set>
#include "gguf.h"
#include "basalt.h"
#include "../core/config.h"

namespace formats {

struct GgufQwen4Source : TensorSource {
  enum class Perm : uint8_t { None, VRowsQkv, VRows, VRows1, VCols, VConv, Conv, ALog, VVec, Row1, Cols, Minus1 };
  struct Part { int shard; std::string src; int64_t r0, nr; };  // rows [r0, r0 + nr) of a source tensor (nr < 0: all)
  struct Map { std::vector<Part> parts; Perm perm; int bits; int64_t c0 = 0; };  // parts concatenated along rows, then perm
  // (Cols: columns [c0, c0 + the shape's K) of the one part; Minus1: every value - 1)
  std::vector<std::unique_ptr<GgufSource>> shards;
  std::map<std::string, Map> m;  // canonical name -> parts + transform + precision class (0: stays bf16)
  std::map<int, std::string> by_fd;
  int nk = 0, nv = 0, dk = 0, dv = 0, layers = 0, interval = 0;
  std::string sha;

  [[noreturn]] void bad(const std::string& w) const { fprintf(stderr, "GGUF %s: %s\n", dir.c_str(), w.c_str()); exit(1); }
  const GgufSource& g0() const { return *shards[0]; }
  int64_t meta(const std::string& k) const {
    if (!g0().cfg.has(k)) bad("metadata " + k + " missing");
    int64_t v = 0;
    try { v = g0().cfg[k].i64(); } catch (const std::exception&) { bad("metadata " + k + " is not an integer"); }
    if (v < 0 || v > (1ll << 31) - 1) bad("metadata " + k + " out of range");  // callers narrow to int (GGUF-THREATS 6.2)
    return v;
  }
  int shard_of(const std::string& s) const {
    for (size_t i = 0; i < shards.size(); i++) if (shards[i]->t.count(s)) return (int)i;
    return -1;
  }
  bool has(const std::string& s) const { return shard_of(s) >= 0; }
  const TensorInfo& src_info(const std::string& s) const { return shards[shard_of(s)]->t.at(s); }
  uint32_t src_type(const std::string& s) const { return shards[shard_of(s)]->gtype.at(s); }

  // The precision class of a GGUF type: 8 for Q6_K and wider (and F32 / F16 / BF16 / Q8_0), 4 for 4-bit types and below
  // (3-bit types go up to 4), and `mid` (GGUF_MID_BITS, default 0 = 8: never below the source) for the 5-bit types.
  static int bits_class(uint32_t ty, int mid) {
    switch (ty) {
      case gguf::F32: case gguf::F16: case gguf::BF16: case gguf::Q8_0: case gguf::Q6_K: return 8;
      case basalt::kI8Row: case basalt::kF8Row: return 8;  // Basalt int8 / FP8 rows (basalt.h)
      case gguf::Q5_K: case gguf::Q5_0: case gguf::Q5_1: return mid;
      default: return 4;  // Q4_0, Q4_K, IQ4_NL, IQ4_XS, Q3_K, IQ3_S (and anything narrower)
    }
  }
  int mid_bits = 8;
  std::map<std::string, std::pair<int, int>> census;
  // GGUF_NATIVE (gap-gguf lane, 12 Dec 2026; ops decision D5a): routed-expert stacks whose GGUF type has a native
  // block kernel (kernels/moe/moe_gg.metal) keep the file's blocks. They leave this source's tensor set (never
  // dequantised, never re-quantised, never written to the conversion cache) and are read by native_read().
  bool native = false;
  std::map<std::string, std::string> native_src;  // canonical weight name -> source tensor
  static bool native_type(uint32_t ty) {
    return ty == gguf::Q4_K || ty == gguf::Q5_K || ty == gguf::Q6_K || ty == gguf::Q8_0 || ty == gguf::IQ4_XS ||
           ty == nvfp4::kType;  // Basalt's NVFP4 experts, repacked to type-100 rows by BasaltShard
  }  // "TYPE -> N-bit" -> (tensors, 0)

  // The shards of a split GGUF (<stem>-0000k-of-0000n.gguf, split.count), opened in order; a single file as is.
  static std::vector<std::string> shard_paths(const std::string& first) {
    std::smatch mm;
    static const std::regex re("^(.*)-([0-9]{5})-of-([0-9]{5})\\.gguf$");
    if (!std::regex_match(first, mm, re)) return {first};
    const int n = std::stoi(mm[3].str());
    std::vector<std::string> v;
    for (int i = 1; i <= n; i++) {
      char b[32];
      snprintf(b, sizeof b, "-%05d-of-%05d.gguf", i, n);
      v.push_back(mm[1].str() + b);
    }
    return v;
  }

  // A Basalt pack (basalt.h): one shard that serves the pack's own storage. Its experts (NVFP4) and n-gram table
  // (IQ4_NL) are always native (GGUF_NATIVE is not consulted), its int8 linears go to MLX affine 8 by affine_direct.
  bool basalt = false;
  const BasaltShard* pack() const { return basalt ? static_cast<const BasaltShard*>(shards[0].get()) : nullptr; }
  explicit GgufQwen4Source(const std::string& first) {
    if (basalt::is_pack(first)) {
      basalt = true;
      shards.push_back(std::make_unique<BasaltShard>(first));
    } else {
      for (auto& p : shard_paths(first)) shards.push_back(std::make_unique<GgufSource>(p));
    }
    init(first);
  }
  void init(const std::string& first) {
    native = basalt || knob::i(KN::GGUF_NATIVE) != 0;
    mid_bits = knob::i(KN::GGUF_MID_BITS);
    if (mid_bits == 0) mid_bits = 8;  // default: never below the source
    if (mid_bits != 4 && mid_bits != 8) bad("GGUF_MID_BITS must be 0 (default, = 8), 4 or 8");
    dir = first;
    if (g0().cfg["general.architecture"].s != "qwen4exp") bad("general.architecture is " + g0().cfg["general.architecture"].s + ", not qwen4exp");
    if (g0().cfg.has("split.count") && (size_t)meta("split.count") != shards.size()) bad("split.count does not match the shard files");
    for (auto& s : shards) sha += s->id().substr(0, 16);
    if (native) sha = "native-" + sha;  // another tensor set: never the requantising load's conversion cache entry
    const std::string a = "qwen4exp.";
    const int blocks = (int)meta(a + "block_count"), nextn = g0().cfg.has(a + "nextn_predict_layers") ? (int)meta(a + "nextn_predict_layers") : 0;
    layers = blocks - nextn;
    interval = (int)meta(a + "full_attention_interval");
    nk = (int)meta(a + "ssm.group_count");
    nv = (int)meta(a + "ssm.time_step_rank");
    dk = (int)meta(a + "ssm.state_size");
    dv = (int)(meta(a + "ssm.inner_size") / std::max(nv, 1));
    const int hd = (int)meta(a + "attention.key_length"), H = (int)meta(a + "embedding_length");
    if (layers < 1 || interval < 1 || nk < 1 || nv % nk || dv < 1) bad("qwen4exp geometry");
    // ---- config.json (text_config) for Qwen35Config's Qwen4 path, from the metadata
    auto num = [](double x) { json::Value v; v.type = json::Value::Num; v.n = x; if (x == std::floor(x) && std::fabs(x) < 9e18) { v.ll = (long long)x; v.exact = true; } return v; };
    auto str = [](const std::string& s) { json::Value v; v.type = json::Value::Str; v.s = s; return v; };
    auto arr = [&](const std::vector<double>& xs) { json::Value v; v.type = json::Value::Arr; for (double x : xs) v.a.push_back(num(x)); return v; };
    auto boolv = [](bool b) { json::Value v; v.type = json::Value::Bool; v.b = b; return v; };
    auto metaf = [&](const std::string& k) { if (!g0().cfg.has(k)) bad("metadata " + k + " missing"); return g0().cfg[k].n; };
    auto meta_arr = [&](const std::string& k) {
      if (!g0().cfg.has(k) || g0().cfg[k].type != json::Value::Arr) bad("metadata " + k + " missing");
      std::vector<double> v;
      for (auto& e : g0().cfg[k].a) v.push_back(e.n);
      return v;
    };
    json::Value tc, rp;
    tc.type = rp.type = json::Value::Obj;
    tc.o["model_type"] = str("qwen4_moe_text");
    tc.o["hidden_size"] = num(H);
    tc.o["num_hidden_layers"] = num(layers);
    tc.o["num_attention_heads"] = num((double)meta(a + "attention.head_count"));
    tc.o["num_key_value_heads"] = num((double)meta(a + "attention.head_count_kv"));
    tc.o["head_dim"] = num(hd);
    tc.o["full_attention_interval"] = num(interval);
    json::Value lt;
    lt.type = json::Value::Arr;
    for (int l = 0; l < layers; l++) lt.a.push_back(str((l + 1) % interval ? "linear_attention" : "full_attention"));
    tc.o["layer_types"] = lt;
    tc.o["linear_num_key_heads"] = num(nk);
    tc.o["linear_num_value_heads"] = num(nv);
    tc.o["linear_key_head_dim"] = num(dk);
    tc.o["linear_value_head_dim"] = num(dv);
    tc.o["linear_conv_kernel_dim"] = num((double)meta(a + "ssm.conv_kernel"));
    tc.o["rms_norm_eps"] = num(metaf(a + "attention.layer_norm_rms_epsilon"));
    tc.o["num_experts"] = num((double)meta(a + "expert_count"));
    tc.o["num_experts_per_tok"] = num((double)meta(a + "expert_used_count"));
    tc.o["moe_intermediate_size"] = num((double)meta(a + "expert_feed_forward_length"));
    tc.o["shared_expert_intermediate_size"] = num((double)meta(a + "expert_shared_feed_forward_length"));
    tc.o["hc_count"] = num((double)meta(a + "hyper_connection.count"));
    tc.o["hc_lowrank"] = num((double)meta(a + "hyper_connection.low_rank"));
    tc.o["indexer_n_heads"] = num((double)meta(a + "attention.indexer.head_count"));
    tc.o["indexer_head_dim"] = num((double)meta(a + "attention.indexer.key_length"));
    tc.o["indexer_budget"] = num((double)meta(a + "attention.indexer.top_k"));
    tc.o["indexer_kv_heads"] = num(1);
    {
      double ratio = 0;
      for (double r : meta_arr(a + "attention.compress_ratios")) if (r > 0) { ratio = r; break; }
      if (ratio <= 0) bad("attention.compress_ratios has no full-attention ratio");
      tc.o["indexer_compress_ratio"] = num(ratio);
    }
    const double rd = (double)meta(a + "rope.dimension_count");
    rp.o["rope_theta"] = num(metaf(a + "rope.freq_base"));
    rp.o["partial_rotary_factor"] = num(rd / hd);
    rp.o["rope_type"] = str("default");
    rp.o["mrope_interleaved"] = boolv(true);
    {
      auto sec = meta_arr(a + "rope.dimension_sections");
      while (!sec.empty() && sec.back() == 0) sec.pop_back();
      rp.o["mrope_section"] = arr(sec);
    }
    tc.o["rope_parameters"] = rp;
    tc.o["partial_rotary_factor"] = num(rd / hd);
    tc.o["output_gate_type"] = str("sigmoid");
    tc.o["mamba_ssm_dtype"] = str("float32");
    // PLE: 0-based layers in the GGUF, 1-based ple_layer_ids in the HF config
    {
      json::Value ids;
      ids.type = json::Value::Arr;
      for (double l : meta_arr(a + "ple.layers")) ids.a.push_back(num(l + 1));
      tc.o["ple_layer_ids"] = ids;
      const int ngram = (int)meta(a + "ple.ngram_size"), hpn = (int)meta(a + "ple.heads_per_ngram");
      const int heads = (ngram - 1) * hpn, d = (int)meta(a + "embedding_length_per_layer_input");
      tc.o["ngram_size"] = num(ngram);
      tc.o["heads_per_ngram"] = num(hpn);
      tc.o["ple_conv_kernel_size"] = num((double)meta(a + "ple.conv_kernel"));
      tc.o["ple_embed_dim"] = num(heads * d);
      tc.o["eos_token_id"] = num((double)meta(a + "ple.eos_token_id"));
      // the engine derives each head's table size as the (global head + 1)-th prime after ngram_vocab_size_base - 1:
      // recover the base the sizes were built from (the largest multiple of 10^6 below the first size) and check it
      const auto sizes = meta_arr(a + "ple.head_vocab_sizes"), offs = meta_arr(a + "ple.head_offsets");
      if ((int)sizes.size() != heads || (int)offs.size() != heads) bad("ple.head_vocab_sizes / head_offsets: " + std::to_string(heads) + " heads expected");
      ple_sizes.assign(sizes.begin(), sizes.end());
      ple_offs.assign(offs.begin(), offs.end());
      ple_d = d;
      const double base = std::floor(sizes[0] / 1e6) * 1e6;
      tc.o["ngram_vocab_size_base"] = num(base);
      {  // the engine's rule (qwen4.h NgramHash::init) must give exactly these sizes and offsets
        auto prime = [](int64_t v) { if (v < 2) return false; if (v % 2 == 0) return v == 2; for (int64_t d = 3; d * d <= v; d += 2) if (v % d == 0) return false; return true; };
        int64_t pr = (int64_t)base - 1, tot = 0;
        for (int h = 0; h < heads; h++) {
          do pr++; while (!prime(pr));
          if (pr != (int64_t)sizes[h] || tot != (int64_t)offs[h]) bad("ple.head_vocab_sizes / head_offsets do not follow the primes after " + std::to_string((int64_t)base) + " (head " + std::to_string(h) + ")");
          tot += pr;
        }
      }
      ple_mults = meta_arr(a + "ple.layer_multipliers");
      if ((int)ple_mults.size() != ngram) bad("ple.layer_multipliers: " + std::to_string(ngram) + " values expected");
    }
    if (!has("token_embd.weight")) bad("token_embd.weight missing");
    tc.o["vocab_size"] = num((double)src_info("token_embd.weight").shape[0]);
    tc.o["tie_word_embeddings"] = boolv(!has("output.weight"));
    cfg.type = json::Value::Obj;
    cfg.o["model_type"] = str("qwen4_moe");
    cfg.o["text_config"] = tc;
    cfg.o["tie_word_embeddings"] = tc.o["tie_word_embeddings"];
    cfg.o["eos_token_id"] = tc.o["eos_token_id"];

    // ---- the tensor map
    auto put = [&](const std::string& c, std::vector<Part> parts, Perm p, bool linear, std::vector<int64_t> shape = {}, int64_t col0 = 0) {
      if (native && linear && p == Perm::None && parts.size() == 1 && c.find(".switch_mlp.") != std::string::npos &&
          has(parts[0].src) && native_type(src_type(parts[0].src)) && src_info(parts[0].src).shape.size() == 3) {
        if (native_src.count(c) || t.count(c)) bad(c + " mapped twice");
        native_src[c] = parts[0].src;
        census[std::string(gguf::type_info(src_type(parts[0].src)).name) + " -> native"].first++;
        return;
      }
      int64_t rows = 0, K = -1;
      uint32_t ty = gguf::F32;
      int cls = 0;
      for (auto& pt : parts) {
        pt.shard = shard_of(pt.src);
        if (pt.shard < 0) bad("tensor " + pt.src + " missing");
        const TensorInfo& si = shards[pt.shard]->t.at(pt.src);
        int64_t r = 1;
        for (size_t i = 0; i + 1 < si.shape.size(); i++) r *= si.shape[i];
        if (si.shape.size() == 1) r = 1;
        if (pt.nr < 0) pt.nr = r - pt.r0;
        if (pt.r0 < 0 || pt.r0 + pt.nr > r) bad(pt.src + ": row range");
        const int64_t k = si.shape.back();
        if (K >= 0 && k != K) bad(c + ": parts of different widths");
        K = k;
        rows += pt.nr;
        ty = shards[pt.shard]->gtype.at(pt.src);
        cls = std::max(cls, bits_class(ty, mid_bits));
      }
      if (shape.empty()) {  // a whole source tensor keeps its shape; a row slice or a concatenation is [rows, K]
        const TensorInfo& si = shards[parts[0].shard]->t.at(parts[0].src);
        int64_t whole = 1;
        for (size_t i = 0; i + 1 < si.shape.size(); i++) whole *= si.shape[i];
        const bool all = parts.size() == 1 && parts[0].r0 == 0 && (si.shape.size() == 1 || parts[0].nr == whole);
        shape = all ? si.shape : std::vector<int64_t>{rows, K};
      }
      TensorInfo ti;
      ti.dtype = "BF16";
      ti.shape = shape;
      size_t n = 1;
      for (auto d : shape) n *= (size_t)d;
      ti.nbytes = n * 2;
      ti.off = 0;
      ti.fd = -1 - (int)m.size();
      if (t.count(c)) bad(c + " mapped twice");
      t[c] = ti;
      by_fd[ti.fd] = c;
      m[c] = {parts, p, linear ? cls : 0, col0};
      if (linear) census[std::string(gguf::type_info(ty).name) + " -> " + std::to_string(cls) + "-bit"].first++;
    };
    auto one = [](const std::string& s) { return std::vector<Part>{{-1, s, 0, -1}}; };
    auto rows_of = [](const std::string& s, int64_t r0, int64_t nr) { return std::vector<Part>{{-1, s, r0, nr}}; };
    // a merged [a ; b] tensor, or the two halves when llama.cpp kept them apart (FP8 / pre-quantised sources)
    auto merged = [&](const std::string& mrg, const std::string& a1, const std::string& b1, int64_t na, int64_t nb,
                      std::vector<Part>& pa, std::vector<Part>& pb) {
      if (has(mrg)) { pa = rows_of(mrg, 0, na); pb = rows_of(mrg, na, nb); }
      else { pa = one(a1); pb = one(b1); }
    };
    const std::string P = "model.";
    put(P + "embed_tokens.weight", one("token_embd.weight"), Perm::None, true);
    if (has("output.weight")) put("lm_head.weight", one("output.weight"), Perm::None, true);
    put(P + "hyper_connection_mixer.hc_norm.weight", one("output_hc_norm.weight"), Perm::None, false);
    put(P + "hyper_connection_mixer.input_mix_weight_down.weight", one("output_hc_down.weight"), Perm::None, true);
    put(P + "hyper_connection_mixer.input_mix_weight_up.weight", one("output_hc_up.weight"), Perm::None, true);
    const int hl = (int)meta(a + "hyper_connection.low_rank"), hc = (int)meta(a + "hyper_connection.count");
    std::set<int> ple_layers;
    for (double l : meta_arr(a + "ple.layers")) ple_layers.insert((int)l);
    // one decoder block: the trunk's blk.l -> model.layers.l.*, or the MTP block blk.<layers> -> mtp.layers.0.* (attention:
    // the MTP layer is a full-attention QSA layer, never Gated DeltaNet; no PLE)
    auto block = [&](int l, const std::string& b, const std::string& c, bool attention) {
      for (auto [hcn, side] : {std::pair<std::string, std::string>{"attn_hyper_connection.", "attn"}, {"mlp_hyper_connection.", "ffn"}}) {
        put(c + hcn + "hc_norm.weight", one(b + "hc_" + side + "_norm.weight"), Perm::None, false);
        if (has(b + "hc_" + side + "_down_inject.weight")) put(c + hcn + "input_mix_weight_down.weight", one(b + "hc_" + side + "_down_inject.weight"), Perm::None, true);
        else put(c + hcn + "input_mix_weight_down.weight", {{-1, b + "hc_" + side + "_down.weight", 0, -1}, {-1, b + "hc_" + side + "_inject.weight", 0, -1}}, Perm::None, true);
        put(c + hcn + "input_mix_weight_up.weight", one(b + "hc_" + side + "_up.weight"), Perm::None, true);
      }
      (void)hl; (void)hc;
      if (!attention) {  // linear attention (Gated DeltaNet)
        const std::string la = c + "linear_attn.";
        std::vector<Part> qkv, z, beta, alpha;
        merged(b + "attn_qkv_gate.weight", b + "attn_qkv.weight", b + "attn_gate.weight", (int64_t)2 * nk * dk + (int64_t)nv * dv,
               (int64_t)nv * dv, qkv, z);
        merged(b + "ssm_beta_alpha.weight", b + "ssm_beta.weight", b + "ssm_alpha.weight", nv, nv, beta, alpha);
        put(la + "in_proj_qkv.weight", qkv, Perm::VRowsQkv, true);
        put(la + "in_proj_z.weight", z, Perm::VRows, true);
        put(la + "in_proj_b.weight", beta, Perm::VRows1, true);
        put(la + "in_proj_a.weight", alpha, Perm::VRows1, true);
        put(la + "out_proj.weight", one(b + "ssm_out.weight"), Perm::VCols, true);
        const int64_t C = src_info(b + "ssm_conv1d.weight").shape[0], kk = src_info(b + "ssm_conv1d.weight").shape[1];
        put(la + "conv1d.weight", one(b + "ssm_conv1d.weight"), Perm::VConv, false, {C, kk, 1});
        put(la + "A_log", one(b + "ssm_a"), Perm::ALog, false);
        put(la + "dt_bias", one(b + "ssm_dt.bias"), Perm::VVec, false);
        put(la + "norm.weight", one(b + "ssm_norm.weight"), Perm::None, false);
      } else {
        const std::string sa = c + "self_attn.";
        put(sa + "q_proj.weight", one(b + "attn_q.weight"), Perm::None, true);
        put(sa + "k_proj.weight", one(b + "attn_k.weight"), Perm::None, true);
        put(sa + "v_proj.weight", one(b + "attn_v.weight"), Perm::None, true);
        put(sa + "o_proj.weight", one(b + "attn_output.weight"), Perm::None, true);
        put(sa + "q_norm.weight", one(b + "attn_q_norm.weight"), Perm::None, false);
        put(sa + "k_norm.weight", one(b + "attn_k_norm.weight"), Perm::None, false);
        if (has(b + "indexer.q_proj.weight")) {
          put(sa + "indexer.index_qk_proj.weight", {{-1, b + "indexer.q_proj.weight", 0, -1}, {-1, b + "indexer.k_proj.weight", 0, -1}}, Perm::None, true);
          put(sa + "indexer.q_layernorm.weight", one(b + "indexer.q_norm.weight"), Perm::None, false);
          put(sa + "indexer.k_layernorm.weight", one(b + "indexer.k_norm.weight"), Perm::None, false);
        }
      }
      // MoE: router (bf16, as mlx-lm keeps it), shared expert and its gate, the routed experts [E, N, K]
      put(c + "mlp.gate.weight", one(b + "ffn_gate_inp.weight"), Perm::None, false);
      put(c + "mlp.shared_expert_gate.weight", one(b + "ffn_gate_inp_shexp.weight"), Perm::Row1, true, {1, src_info(b + "ffn_gate_inp_shexp.weight").shape.back()});
      for (auto pj : {"gate", "up", "down"}) {
        put(c + "mlp.shared_expert." + pj + "_proj.weight", one(b + "ffn_" + pj + "_shexp.weight"), Perm::None, true);
        put(c + "mlp.switch_mlp." + pj + "_proj.weight", one(b + "ffn_" + pj + "_exps.weight"), Perm::None, true);
      }
      if (ple_layers.count(l)) {
        const std::string pp = c + "ple.";
        const int64_t C = src_info(b + "ple_conv1d.weight").shape[0], kk = src_info(b + "ple_conv1d.weight").shape[1];
        put(pp + "conv1d.weight", one(b + "ple_conv1d.weight"), Perm::Conv, false, {C, kk, 1});
        put(pp + "key_proj.weight", one(b + "ple_key.weight"), Perm::None, true);
        put(pp + "value_proj.weight", one(b + "ple_value.weight"), Perm::None, true);
        put(pp + "norm_conv.weight", one(b + "ple_norm_conv.weight"), Perm::None, false);
        put(pp + "norm_key.weight", one(b + "ple_norm_key.weight"), Perm::None, false);
        put(pp + "norm_query.weight", one(b + "ple_norm_query.weight"), Perm::None, false);
        if (!has("per_layer_token_embd.weight")) bad("per_layer_token_embd.weight missing");
        const TensorInfo& pe = src_info("per_layer_token_embd.weight");
        if (pe.shape.back() != ple_d) bad("per_layer_token_embd row width " + std::to_string(pe.shape.back()) + " != " + std::to_string(ple_d));
        if (basalt) {  // the IQ4_NL table is read per step from the mapped pack (PleTable::load_iq4): no head tensors
          if (pe.shape[0] < (int64_t)(ple_offs.back() + ple_sizes.back())) bad("per_layer_token_embd has fewer rows than the heads' total");
          ple_prefix = pp + "ple_embedding.ngram_embedding";
        } else
        for (size_t h = 0; h < ple_sizes.size(); h++)
          put(pp + "ple_embedding.ngram_embedding." + std::to_string(h) + ".weight",
              rows_of("per_layer_token_embd.weight", (int64_t)ple_offs[h], (int64_t)ple_sizes[h]), Perm::None, true);
      }
    };
    for (int l = 0; l < layers; l++)
      block(l, "blk." + std::to_string(l) + ".", P + "layers." + std::to_string(l) + ".", (l + 1) % interval == 0);
    if (nextn == 1 && has("blk." + std::to_string(layers) + ".nextn.eh_proj.weight")) {  // the MTP head (MTP=1 drafts with it)
      const std::string b = "blk." + std::to_string(layers) + ".", n = b + "nextn.";
      block(-1, b, "mtp.layers.0.", true);
      const TensorInfo& eh = src_info(n + "eh_proj.weight");
      if (eh.shape.size() != 2 || eh.shape[1] != 2 * H) bad(n + "eh_proj.weight: expected [H, 2H]");
      put("mtp.fc_embedding.weight", one(n + "eh_proj.weight"), Perm::Cols, true, {eh.shape[0], (int64_t)H}, 0);
      put("mtp.fc_hidden.weight", one(n + "eh_proj.weight"), Perm::Cols, true, {eh.shape[0], (int64_t)H}, H);
      put("mtp.pre_fc_norm_embedding.weight", one(n + "enorm.weight"), Perm::Minus1, false);
      put("mtp.pre_fc_norm_hidden.weight", one(n + "hnorm.weight"), Perm::Minus1, false);
      put("mtp.hyper_connection_mixer.hc_norm.weight", one(n + "hc_head_norm.weight"), Perm::None, false);
      put("mtp.hyper_connection_mixer.input_mix_weight_down.weight", one(n + "hc_head_down.weight"), Perm::None, true);
      put("mtp.hyper_connection_mixer.input_mix_weight_up.weight", one(n + "hc_head_up.weight"), Perm::None, true);
      tc.o["mtp_num_hidden_layers"] = num(1);
      cfg.o["text_config"] = tc;
    }
    {  // the precision classes taken (a GGUF's linears re-quantised to MLX affine group 64 at these widths)
      std::string line;
      for (auto& [k, v] : census) line += (line.empty() ? "" : ", ") + k + " x" + std::to_string(v.first);
      fprintf(stderr, "GGUF qwen4exp (%zu file%s): linears %s%s%s\n", shards.size(), shards.size() > 1 ? "s" : "", line.c_str(),
              native ? " (GGUF_NATIVE: routed experts in their stored blocks)" : "",
              mid_bits == 4 ? " (5-bit types -> 4: GGUF_MID_BITS=4, the tight-memory opt-in)" : " (5-bit types -> 8, never below the source; GGUF_MID_BITS=4 for tight memory)");
    }
    // the n-gram multipliers, as tools/qwen4_ple_multipliers.py writes them (mlx-lm checks them in sanitize)
    TensorInfo mi;
    mi.dtype = "I64";
    mi.shape = {(int64_t)ple_mults.size()};
    mi.nbytes = ple_mults.size() * 8;
    mi.fd = -1 - (int)m.size() - 1000000;
    mi.off = 0;
    for (int l : ple_layers) {
      const std::string mn = P + "layers." + std::to_string(l) + ".ple.ple_embedding.layer_multipliers";
      t[mn] = mi;
      mult_name = mn;
    }
  }
  std::vector<double> ple_sizes, ple_offs, ple_mults;
  int64_t ple_d = 0;
  std::string ple_prefix;  // a Basalt pack: the canonical ngram_embedding prefix whose table is native (else empty)
  struct NgramIq4 { int fd; uint64_t off; int64_t rows, W; std::vector<int64_t> sizes, offs; };
  // The IQ4_NL n-gram table of a Basalt pack (rows of W values, W / 32 blocks of 18 B), for PleTable::load_iq4
  bool ngram_iq4(const std::string& canon_prefix, NgramIq4& out) const {
    const BasaltShard* p = pack();
    if (!p || canon_prefix != ple_prefix || !p->ple_rows) return false;
    out = {p->fd, p->ple_off, p->ple_rows, p->ple_W, {}, {}};
    for (double v : ple_sizes) out.sizes.push_back((int64_t)v);
    for (double v : ple_offs) out.offs.push_back((int64_t)v);
    return true;
  }

  // A native expert stack: the canonical weights' source tensors [E, N_i, K] (one GGUF type), stacked along N per
  // expert as [E][sum N_i][row bytes] exactly as the file stores each row's blocks.
  struct NativeStack { uint32_t type = 0; int E = 0, N = 0, K = 0; size_t rb = 0; std::vector<std::string> srcs; std::vector<int> ns; };
  bool native_has(const std::string& c) const { return native_src.count(c) > 0; }
  // nv_hdr false (NVFP4_ROWHDR=0): Basalt's NVFP4 stacks as type-101 rows plus a side table (nvfp4.h)
  NativeStack native_stack(const std::vector<std::string>& canon, bool nv_hdr = true) const {
    NativeStack st;
    for (auto& c : canon) {
      auto it = native_src.find(c);
      if (it == native_src.end()) bad(c + ": not a native stack");
      const std::string& s = it->second;
      const TensorInfo& si = src_info(s);
      const uint32_t ty = src_type(s);
      if (si.shape.size() != 3) bad(s + ": a native expert stack must be [E, N, K]");
      const int64_t E = si.shape[0], N = si.shape[1], K = si.shape[2];
      const gguf::TypeInfo inf = gguf::type_info(ty);
      if (!native_type(ty) || !inf.block || K % inf.block || K % 512 || E < 1 || E > 4096 || N < 1 || N > (1 << 20) || K > (1 << 20) ||
          (ty == nvfp4::kType && !basalt))
        bad(s + ": unsupported native stack (" + inf.name + " [" + std::to_string(E) + ", " + std::to_string(N) + ", " + std::to_string(K) + "])");
      const bool side = ty == nvfp4::kType && !nv_hdr;
      const uint32_t sty = side ? nvfp4::kTypeSide : ty;
      const size_t srb = ty == nvfp4::kType ? nvfp4::row_bytes(K) : (size_t)(K / inf.block) * inf.bytes;  // the shard's rows
      if (st.srcs.empty()) { st.type = sty; st.E = (int)E; st.K = (int)K; st.rb = side ? nvfp4::row_bytes(K, false) : srb; }
      else if (sty != st.type || E != st.E || K != st.K)
        bad(s + ": parts of one native stack differ in type or shape (" + inf.name + " vs " + gguf::type_info(st.type).name + ")");
      if (shards[shard_of(s)]->row_bytes(s) != srb) bad(s + ": row bytes");
      st.srcs.push_back(s);
      st.ns.push_back((int)N);
      st.N += (int)N;
    }
    if (st.srcs.empty()) bad("empty native stack");
    return st;
  }
  size_t native_bytes(const NativeStack& st) const { return (size_t)st.E * st.N * st.rb; }
  // Fill dst (cap bytes, >= native_bytes) with the stack; every read is bounds-checked by GgufSource::read_raw_rows.
  // Type 101 (Basalt NVFP4 without row headers): s2tab[e * parts + i] = part i's weight_scale_2 of expert e.
  void native_read(const NativeStack& st, uint8_t* dst, size_t cap, float* s2tab = nullptr) const {
    if (cap < native_bytes(st)) bad("native stack: destination too small");
    if (st.type == nvfp4::kTypeSide) {
      if (!basalt || !s2tab) bad("native stack: type 101 needs a Basalt pack and a scale table");
      const size_t np = st.srcs.size();
      std::vector<float> s2e((size_t)st.E);
      int n0 = 0;
      for (size_t i = 0; i < np; i++) {
        const int N = st.ns[i];
        if (np == 1) pack()->read_nv_rows(st.srcs[i], 0, (int64_t)st.E * N, dst, cap, false, s2e.data());
        else {
          std::vector<uint8_t> tmp((size_t)st.E * N * st.rb);
          pack()->read_nv_rows(st.srcs[i], 0, (int64_t)st.E * N, tmp.data(), tmp.size(), false, s2e.data());
          for (int e = 0; e < st.E; e++)
            memcpy(dst + ((size_t)e * st.N + n0) * st.rb, tmp.data() + (size_t)e * N * st.rb, (size_t)N * st.rb);
        }
        for (int e = 0; e < st.E; e++) s2tab[(size_t)e * np + i] = s2e[(size_t)e];
        n0 += N;
      }
      return;
    }
    if (st.srcs.size() == 1) {
      const GgufSource& g = *shards[shard_of(st.srcs[0])];
      g.read_raw_rows(st.srcs[0], 0, (int64_t)st.E * st.N, dst, cap);
      return;
    }
    int n0 = 0;
    for (size_t i = 0; i < st.srcs.size(); i++) {
      const GgufSource& g = *shards[shard_of(st.srcs[i])];
      const int N = st.ns[i];
      std::vector<uint8_t> tmp((size_t)st.E * N * st.rb);
      g.read_raw_rows(st.srcs[i], 0, (int64_t)st.E * N, tmp.data(), tmp.size());
      for (int e = 0; e < st.E; e++)
        memcpy(dst + ((size_t)e * st.N + n0) * st.rb, tmp.data() + (size_t)e * N * st.rb, (size_t)N * st.rb);
      n0 += N;
    }
  }
  std::string mult_name;

  // ConvertedSource's precision hook: the MLX affine width for a canonical linear (0: keep bf16 / not a linear)
  int bits_for(const std::string& c) const {
    auto it = m.find(c);
    return it == m.end() ? 0 : it->second.bits;
  }

  // Basalt's int8 rows straight to MLX affine 8-bit: code = c + 128, scale = bf16(s), bias = -128 x bf16(s) (exact: a
  // power-of-two multiple), so a value is bf16(s) x c: the stored int8 code times its row scale rounded once to bf16
  // (relative 2^-9), where a bf16 read then MLX's rule would round every value and then re-quantise it. The same row
  // and column moves as read() (V-head order, concatenated parts); the row scale follows its row.
  bool affine_direct(const TensorInfo& ti, int bits, int gs, uint8_t* q, uint16_t* s, uint16_t* b) const override {
    if (!basalt || bits != 8 || ti.fd >= 0 || !by_fd.count(ti.fd)) return false;
    const auto& mp = m.at(by_fd.at(ti.fd));
    for (auto& pt : mp.parts) if (shards[pt.shard]->gtype.at(pt.src) != basalt::kI8Row) return false;
    if (mp.perm != Perm::None && mp.perm != Perm::VRowsQkv && mp.perm != Perm::VRows && mp.perm != Perm::VCols) return false;
    const BasaltShard& p = *pack();
    std::vector<int8_t> c, cc;
    std::vector<float> sc, ss;
    for (auto& pt : mp.parts) {
      p.read_rowq(pt.src, pt.r0, pt.nr, cc, ss);
      c.insert(c.end(), cc.begin(), cc.end());
      sc.insert(sc.end(), ss.begin(), ss.end());
    }
    const int64_t rows = (int64_t)sc.size(), K = rows ? (int64_t)c.size() / rows : 0;
    if (!rows || K % gs || (int64_t)c.size() != rows * K || ti.shape.back() != K) bad("affine_direct: shape");
    std::vector<int8_t> y(c.size());
    std::vector<float> ys(sc.size());
    const int64_t vstart = (int64_t)2 * nk * dk;
    for (int64_t r = 0; r < rows; r++) {
      int64_t to = r;
      if (mp.perm == Perm::VRowsQkv) to = r < vstart ? r : vstart + grouped_of_tiled(r - vstart, dv);
      else if (mp.perm == Perm::VRows) to = grouped_of_tiled(r, dv);
      ys[to] = sc[r];
      if (mp.perm == Perm::VCols)
        for (int64_t k = 0; k < K; k++) y[(size_t)to * K + grouped_of_tiled(k, dv)] = c[(size_t)r * K + k];
      else memcpy(&y[(size_t)to * K], &c[(size_t)r * K], (size_t)K);
    }
    const int64_t G = K / gs;
    for (int64_t r = 0; r < rows; r++) {
      const uint16_t sb = f_bf16(ys[r]);
      const uint16_t bb = f_bf16(-128.0f * bf16_f(sb));
      for (int64_t g = 0; g < G; g++) s[r * G + g] = sb, b[r * G + g] = bb;
      for (int64_t k = 0; k < K; k++) q[(size_t)r * K + k] = (uint8_t)((int)y[(size_t)r * K + k] + 128);
    }
    return true;
  }

  // tiled index -> grouped index of one V-head unit: llama.cpp wrote grouped [k][r][d] as tiled [r][k][d]
  int64_t grouped_of_tiled(int64_t i, int64_t d) const {
    const int64_t r = nv / nk, unit = i / d, off = i % d, rr = unit / nk, kk = unit % nk;
    return (kk * r + rr) * d + off;
  }

  void read(const TensorInfo& ti, void* dst) const override {
    if (ti.dtype == "I64") {  // the multipliers (exact: the metadata holds them as integers below 2^53)
      int64_t* o = (int64_t*)dst;
      for (size_t i = 0; i < ple_mults.size(); i++) o[i] = (int64_t)ple_mults[i];
      return;
    }
    const auto& mp = m.at(by_fd.at(ti.fd));
    uint16_t* o = (uint16_t*)dst;
    const int64_t K = ti.shape.size() == 3 && mp.perm != Perm::VConv && mp.perm != Perm::Conv ? ti.shape[2] : ti.shape.size() >= 2 ? ti.shape[1] : ti.shape[0];
    if (mp.perm == Perm::Cols || mp.perm == Perm::Minus1) {  // small tensors (the MTP head's eh_proj halves, its pre-fc norms)
      const Part& pt = mp.parts.at(0);
      const GgufSource& g = *shards[pt.shard];
      const int64_t SK = g.t.at(pt.src).shape.back();
      auto f = g.dequant_rows(pt.src, pt.r0, pt.nr);
      if (mp.perm == Perm::Minus1) {
        for (auto& x : f) x -= 1.0f;
        to_bf16(f.data(), o, f.size());
        return;
      }
      const int64_t rows = pt.nr, nc = ti.shape.back();
      if (mp.c0 < 0 || mp.c0 + nc > SK) bad(pt.src + ": column range");
      std::vector<float> y((size_t)rows * nc);
      for (int64_t r = 0; r < rows; r++) memcpy(&y[(size_t)r * nc], &f[(size_t)r * SK + mp.c0], (size_t)nc * 4);
      to_bf16(y.data(), o, y.size());
      return;
    }
    if (mp.perm == Perm::None || mp.perm == Perm::Row1 || mp.perm == Perm::Conv) {  // in row chunks: no whole-tensor fp32 copy
      size_t at = 0;
      for (auto& pt : mp.parts) {
        const GgufSource& g = *shards[pt.shard];
        const int64_t k = g.t.at(pt.src).shape.back();
        const int64_t chunk = std::max<int64_t>(1, (64 << 20) / std::max<int64_t>(k, 1));
        for (int64_t r0 = 0; r0 < pt.nr; r0 += chunk) {
          const int64_t nr = std::min(chunk, pt.nr - r0);
          auto f = g.dequant_rows(pt.src, pt.r0 + r0, nr);
          to_bf16(f.data(), o + at, f.size());
          at += f.size();
        }
      }
      (void)K;
      return;
    }
    // the V-head transforms: whole tensors (all small: at most 12,288 x 2,048)
    std::vector<float> f;
    for (auto& pt : mp.parts) {
      auto x = shards[pt.shard]->dequant_rows(pt.src, pt.r0, pt.nr);
      f.insert(f.end(), x.begin(), x.end());
    }
    const TensorInfo& s0 = shards[mp.parts[0].shard]->t.at(mp.parts[0].src);
    const int64_t SK = s0.shape.back();
    int64_t rows = (int64_t)f.size() / std::max<int64_t>(SK, 1);
    std::vector<float> y(f.size());
    const int64_t vstart = (int64_t)2 * nk * dk;  // in_proj_qkv rows / conv channels before V: q, k
    switch (mp.perm) {
      case Perm::VRowsQkv: case Perm::VConv:
        for (int64_t r = 0; r < rows; r++) {
          const int64_t to = r < vstart ? r : vstart + grouped_of_tiled(r - vstart, dv);
          memcpy(&y[(size_t)to * SK], &f[(size_t)r * SK], (size_t)SK * 4);
        }
        break;
      case Perm::VRows: case Perm::VRows1: {
        const int64_t d = mp.perm == Perm::VRows ? dv : 1;
        for (int64_t r = 0; r < rows; r++) memcpy(&y[(size_t)grouped_of_tiled(r, d) * SK], &f[(size_t)r * SK], (size_t)SK * 4);
        break;
      }
      case Perm::VCols:
        for (int64_t r = 0; r < rows; r++)
          for (int64_t k = 0; k < SK; k++) y[(size_t)r * SK + grouped_of_tiled(k, dv)] = f[(size_t)r * SK + k];
        break;
      case Perm::ALog: case Perm::VVec:
        for (int64_t i = 0; i < (int64_t)f.size(); i++) y[grouped_of_tiled(i, 1)] = mp.perm == Perm::ALog ? std::log(-f[i]) : f[i];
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
  std::string id() const override { return sha; }
  std::string kind() const override { return "gguf-qwen4"; }
};

}  // namespace formats

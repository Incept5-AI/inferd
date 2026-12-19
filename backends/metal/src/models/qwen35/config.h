// Qwen35Config: the config.json of every Qwen35-served family (Qwen3.5/3.6/3.8 dense and MoE, Flash-Next, Gemma-4,
// Glimmer), parsed and validated, plus the cache layout it implies (refactor P11c: moved out of src/qwen35.h
// unchanged).
#pragma once
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "../../core/cache.h"
#include "../../core/config.h"
#include "../../core/json.h"
#include "args.h"

struct Qwen35Config {
  // Kernel capacities the config is checked against (validate; Codex review 2026-11-04, R02). weights_test covers the
  // boundaries; a kernel that changes one of these must change it here.
  static constexpr int kMaxExperts = 512, kConvK = 4, kGdnDk = 128, kMaxHeadDim = 512;
  int hidden, inter, layers, vocab, interval = 0;
  int hq, hkv, dh, rot;
  int lhk = 0, lhv = 0, ldk = 0, ldv = 0, conv_k = 0;
  float eps, theta;
  int experts = 0, topk = 0, moe_inter = 0;  // MoE (qwen3_5_moe): routed experts; inter is then the shared expert's

  // Parsed, then validated centrally (Codex review 2026-11-03, R01): a malformed config.json stops the load with a
  // message instead of throwing out of a constructor or reaching a zero divisor or an int overflow later.
  explicit Qwen35Config(const json::Value& root) {
    try {
      parse(root);
    } catch (std::exception& e) {
      fprintf(stderr, "invalid config.json: %s\n", e.what());
      exit(1);
    }
    validate();
    loop_parse();
    const int budget = (int)knob::strict(KN::QSA_INDEXER_BUDGET);
    if (budget != 0) {
      if (budget != 2048 && budget != 4096 && budget != 8192)
        bad_config("QSA_INDEXER_BUDGET must be 0, 2048, 4096 or 8192");
      if (!qwen4 || !qsa || qsa_ratio != 4 || knob::on(KN::QSA_DENSE))
        bad_config("QSA_INDEXER_BUDGET requires Flash-Next with active QSA and 4-token blocks");
      qsa_topk = budget / qsa_ratio;
    }
  }
  [[noreturn]] static void bad_config(const std::string& what) {
    fprintf(stderr, "invalid or unsupported config.json: %s\n", what.c_str());
    exit(1);
  }
  void validate() const {
    auto in = [](int64_t v, int64_t lo, int64_t hi) { return v >= lo && v <= hi; };
    if (!in(hidden, 64, 1 << 16) || hidden % 64) bad_config("hidden_size " + std::to_string(hidden));
    if (!in(layers, 1, 1024)) bad_config("num_hidden_layers " + std::to_string(layers));
    if (!in(vocab, 1, 1 << 24)) bad_config("vocab_size " + std::to_string(vocab));
    if (!in(hq, 1, 1024) || !in(hkv, 1, 1024) || hq % hkv) bad_config("attention heads " + std::to_string(hq) + "/" + std::to_string(hkv));
    if (!in(dh, 1, 1024) || dh % 2) bad_config("head_dim " + std::to_string(dh));
    if (!in(rot, 0, dh) || rot % 2) bad_config("rotary dims " + std::to_string(rot));
    if (!in(inter, 0, 1 << 20)) bad_config("intermediate_size " + std::to_string(inter));
    if (!(std::isfinite(eps) && eps > 0) || !std::isfinite(theta) || theta < 0) bad_config("rms_norm_eps / rope_theta");
    if (!std::isfinite(post_eps) || !std::isfinite(qk_scale) || !std::isfinite(out_mult) || !std::isfinite(softcap))
      bad_config("non-finite norm/scale constants");
    if (!in(interval, 0, layers)) bad_config("full_attention_interval " + std::to_string(interval));
    if (!kind.empty() && (int)kind.size() != layers) bad_config("layer_types has " + std::to_string(kind.size()) + " entries");
    if ((glimmer || gemma) && (int)kind.size() != layers) bad_config("layer_types is required for this model type");
    if (window < 0) bad_config("sliding_window");
    if (interval) {  // GDN layers: divisors and the state geometry
      if (!in(lhk, 1, 1024) || !in(lhv, 1, 1024) || lhv % lhk || !in(ldk, 1, 1024) || !in(ldv, 1, 1024) || !in(conv_k, 2, 64))
        bad_config("linear attention geometry");
      // What the GDN kernels are written for (Codex review 2026-11-04, R02): gdn_conv / gdn_conv_replay / the tree and
      // prefill convs keep 3 state rows and 4 taps per channel, and gdn_step / gdn_replay / gdn_step_tree hold
      // Dk = 32 lanes x 4 state values. Anything else reads or writes past the conv / SSM state slots.
      if (conv_k != kConvK) bad_config("linear_conv_kernel_dim " + std::to_string(conv_k) + " (supported: 4)");
      if (ldk != kGdnDk) bad_config("linear_key_head_dim " + std::to_string(ldk) + " (supported: 128)");
    }
    if (experts && (!in(experts, 1, 1 << 16) || !in(topk, 1, experts) || !in(moe_inter, 1, 1 << 20)))
      bad_config("MoE geometry " + std::to_string(experts) + "/" + std::to_string(topk));
    // Routing kernels (R02): moe_route / moe_route_bf keep E / 32 values per SIMD lane in float v[16] and moe_sort
    // counts experts in 1,024-entry threadgroup tables, so at most 512 experts (E = 513 indexed v[16]).
    if (experts > kMaxExperts)
      bad_config("num_experts " + std::to_string(experts) + " (the routing kernels support at most 512)");
    // attn_prep stages one head in threadgroup float xn[512] (every attention layer, every step).
    if (dh > kMaxHeadDim || (gemma && gdh > kMaxHeadDim))
      bad_config("head_dim " + std::to_string(std::max(dh, gemma ? gdh : 0)) + " (attention supports at most 512)");
    if (gemma && (!in(gdh, 1, 1024) || !in(ghkv, 1, 1024) || hq % ghkv || !in(grot, 0, gdh) || grot % 2))
      bad_config("global attention geometry");
    if (qwen4) {
      if (!in(hc, 1, 64) || !in(hc_low, 0, 1 << 16)) bad_config("hc_count / hc_lowrank");
      for (int l : ple_ids) if (!in(l, 0, layers - 1)) bad_config("ple_layer_ids");
    }
    if (qsa && (!in(qsa_heads, 1, 64) || !in(qsa_dim, 32, 256) || !in(qsa_ratio, 1, KV_BLOCK) || !in(qsa_topk, 0, 1 << 24)))
      bad_config("QSA indexer geometry");
  }
  void parse(const json::Value& root) {
    const json::Value& c = root.has("text_config") ? root["text_config"] : root;
    if (c.has("model_type") && c["model_type"].s == "glm_moe_dsa")  // removed after v0.7.2 (tier 3)
      bad_config("GLM-5.3 (glm_moe_dsa) is no longer supported: v0.7.2 is the last release that serves it (git tag last-with-glm53)");
    hidden = c["hidden_size"].i();
    // tie_word_embeddings, text_config's first, then the top level's: -1 when neither says (the loader then keeps its
    // old rule, the embedding as the head when no lm_head is stored: Gemma-4)
    for (const json::Value* v : {&c, &root})
      if (tie < 0 && v->has("tie_word_embeddings") && (*v)["tie_word_embeddings"].type == json::Value::Bool)
        tie = (*v)["tie_word_embeddings"].b ? 1 : 0;
    if (c.has("num_experts") && c["num_experts"].i() > 0) {
      experts = c["num_experts"].i();
      topk = c["num_experts_per_tok"].i();
      moe_inter = c["moe_intermediate_size"].i();
      inter = c["shared_expert_intermediate_size"].i();
    } else {
      inter = c["intermediate_size"].i();
    }
    layers = c["num_hidden_layers"].i();
    vocab = c["vocab_size"].i();
    interval = c["full_attention_interval"].i();
    hq = c["num_attention_heads"].i();
    hkv = c["num_key_value_heads"].i();
    dh = c["head_dim"].i();
    const json::Value& rp = c["rope_parameters"];
    float prf = rp.has("partial_rotary_factor") && rp["partial_rotary_factor"].type == json::Value::Num ? rp["partial_rotary_factor"].n
                : c.has("partial_rotary_factor") ? c["partial_rotary_factor"].n : 1.f;
    theta = rp.has("rope_theta") ? rp["rope_theta"].n : c.has("rope_theta") ? c["rope_theta"].n : 0.f;
    rot = (int)(dh * prf);
    eps = c["rms_norm_eps"].n;
    std::string mt = c.has("model_type") ? c["model_type"].s : "";
    glimmer = mt.rfind("muse_glimmer", 0) == 0;
    gemma = mt.rfind("gemma4", 0) == 0;
    qwen4 = mt.rfind("qwen4_exp", 0) == 0 || mt.rfind("qwen4_moe", 0) == 0;  // Flash-Next, Qwen4-35B-A3B
    if (qwen4) {
      norm_folded = mt.rfind("qwen4_moe", 0) == 0 && !root.has("norms_unfolded");
      norm_detect = mt.rfind("qwen4_moe", 0) == 0;  // the loader checks norm_folded against the weights (Qwen35 ctor)
      qwen4_moe = mt.rfind("qwen4_moe", 0) == 0;    // Qwen4-35B-A3B (not Flash-Next): its MTP drafter's defaults
      // MTP=1 (or DRAFT=mtp): load the checkpoint's own MTP head (mtp.*) as a drafter; its KV is one more attention
      // layer's pool in every KV block, so the server's pool sizing (kv_block_bytes) must know before loading.
      const bool want = knob::mtp_head_wanted();  // the conversion cache checks an entry against it (weights.h)
      if (want && c.has("mtp_num_hidden_layers") && c["mtp_num_hidden_layers"].i() > 0) mtp = 1;
      hc = c["hc_count"].i();
      hc_low = c["hc_lowrank"].i();
      for (auto& v : c["ple_layer_ids"].a) ple_ids.push_back(v.i() - 1);  // one-indexed in the config
      // QSA sparse-attention indexer (QSA=0: off, every attention layer dense, as before 2026-11-02)
      if (c.has("indexer_head_dim") && (knob::on(KN::QSA))) {
        qsa_heads = c["indexer_n_heads"].i();
        qsa_dim = c["indexer_head_dim"].i();
        qsa_ratio = c["indexer_compress_ratio"].i();
        if (qsa_ratio <= 0) bad_config("indexer_compress_ratio");  // a divisor
        qsa_topk = c["indexer_budget"].i() / qsa_ratio;
        qsa = c["indexer_kv_heads"].i() == 1 && qsa_heads == 4 && qsa_dim <= 256 && qsa_dim % 32 == 0 &&
              KV_BLOCK % qsa_ratio == 0 && (hq == 12 * hkv || hq == 8 * hkv) && dh == 256;
        if (!qsa) fprintf(stderr, "QSA: unsupported indexer shape, attention stays dense\n");
      }
    }
    if (c.has("layer_types"))
      for (auto& t : c["layer_types"].a) kind.push_back(t.s == "linear_attention" ? 0 : t.s == "sliding_attention" ? 1 : 2);
    if (c.has("sliding_window") && c["sliding_window"].type != json::Value::Null) window = c["sliding_window"].i();
    if (glimmer) {
      post_eps = c["post_norm_eps"].n;
      qk_scale = c["qk_scale_factor"].n;
      out_mult = c["output_multiplier"].n;
      softcap = c["final_logit_softcapping"].n;
      interval = 0;
      return;
    }
    if (gemma) {  // sliding layers: dh/hkv/theta of rope_parameters.sliding_attention; global: the global_* fields
      post_eps = eps;
      softcap = c["final_logit_softcapping"].n;
      gdh = c["global_head_dim"].i();
      ghkv = c["num_global_key_value_heads"].i();
      k_eq_v = c.has("attention_k_eq_v") && c["attention_k_eq_v"].b;
      const json::Value& rs = rp["sliding_attention"];
      const json::Value& rf = rp["full_attention"];
      theta = rs["rope_theta"].n;
      gtheta = rf["rope_theta"].n;
      grot = (int)(gdh * (rf.has("partial_rotary_factor") ? rf["partial_rotary_factor"].n : 1.f));
      rot = dh;
      interval = 0;
      return;
    }
    interval = c["full_attention_interval"].i();
    lhk = c["linear_num_key_heads"].i();
    lhv = c["linear_num_value_heads"].i();
    ldk = c["linear_key_head_dim"].i();
    ldv = c["linear_value_head_dim"].i();
    conv_k = c["linear_conv_kernel_dim"].i();
  }
  // Dense attention families (no GDN): Muse Glimmer. kind per layer: 0 GDN, 1 sliding attention, 2 full attention.
  bool glimmer = false, gemma = false;
  int tie = -1;  // config tie_word_embeddings: 1 true, 0 false, -1 not stated
  // Qwen3.8-Flash-Next (qwen4_exp): hc residual streams mixed by a rank-hc_low gate around every block (no input
  // norms), n-gram per-layer embeddings on ple_ids, sigmoid-gated GDN output, 512-expert MoE with a bf16 router.
  bool qwen4 = false;
  bool qwen4_moe = false;   // Qwen4-35B-A3B (model_type qwen4_moe), as against Flash-Next (qwen4_exp)
  bool norm_detect = false;  // qwen4_moe: Qwen35::detect_norm_fold sets norm_folded from the hc_norm weights
  bool norm_folded = false;  // zero-centred norms already stored as 1 + w (mlx-lm's qwen4_moe conversion)
  int hc = 1, hc_low = 0;
  int mtp = 0;  // Flash-Next MTP head loaded (one extra attention layer with its own KV pool)
  std::vector<int> ple_ids;
  // Gemma-4: global (full) layers have their own head dim / kv heads / rope (proportional, partial), K = V there,
  // a scaleless norm on V, GELU MLP, a per-layer output scalar, embeddings x sqrt(hidden), attention scale 1.
  int gdh = 0, ghkv = 0, grot = 0;
  float gtheta = 0;
  bool k_eq_v = false;
  bool sandwich() const { return glimmer || gemma; }
  bool global(int l) const { return !kind.empty() && kind[l] == 2; }
  int layer_dh(int l) const { return gemma && global(l) ? gdh : dh; }
  int layer_hkv(int l) const { return gemma && global(l) ? ghkv : hkv; }
  int max_hd() const { int m = 0; for (int l = 0; l < layers; l++) if (!is_linear(l)) m = std::max(m, layer_dh(l) * layer_hkv(l)); return m; }
  int max_dh() const { return gemma ? std::max(dh, gdh) : dh; }
  // KV pool bytes per 32-token block over every attention layer (int8 values + a float scale per head, or bf16)
  // 4-bit KV (KV4=1, with KV8): Qwen3.5-family dense attention with 256-dim heads only (the rotations are 256-point,
  // the NAX tile loads assume it); not Flash-Next (QSA planes, MTP), Gemma-4 or Glimmer.
  // KV8, decided once for the server's pool sizing and the model (they must match): int8 values + a float scale; bf16
  // for Gemma-4 by default.
  bool kv8_wanted() const {
    const bool r = knob::on(KN::KV8, !gemma);
    knob::note(KN::KV8, r, !knob::set(KN::KV8));
    return r;
  }
  bool kv4_ok() const { return !qwen4 && !gemma && !glimmer && mtp == 0 && dh == 256; }
  // The runtime's name for this family (core::ModelInfo::family).
  std::string family() const { return qwen4 ? "qwen4" : gemma ? "gemma4" : glimmer ? "glimmer" : "qwen35"; }
  bool kv4_wanted(bool kv8) const {
    if (!knob::on(KN::KV4)) return false;
    if (!kv8 || !kv4_ok()) { fprintf(stderr, "KV4=1 needs KV8 and a Qwen3.5-family model with 256-dim heads: ignored\n"); return false; }
    return true;
  }
  // Every cache the model keeps (refactor P9, src/core/cache.h), as Qwen35 allocates it. Paged pools in kernel-binding
  // order (Layer::idx): the attention layers, the MTP layer, then the QSA index planes; slot state: the PLE history
  // (ple_hist rows, Flash-Next), then conv tail and matrix state per GDN layer. The server sizes its pool from this
  // before loading (kv_block_bytes), the model allocates through it (CacheStore).
  core::CacheLayout cache_layout(bool kv8, bool kv4, bool state_bf16 = false, int ple_hist = 0) const {
    using core::CacheKind, core::Precision, core::RollbackMode;
    core::CacheLayout lay;
    auto paged = [&](CacheKind k, int layer, const std::string& nm, int pool, int side, int planes, int row,
                     Precision pr, bool sc, int win = 0) {
      core::CacheSpec c;
      c.kind = k, c.layer = layer, c.name = nm, c.pool = pool, c.side = side, c.planes = planes, c.row_elems = row;
      c.prec = pr, c.scales = sc, c.window = win;
      lay.specs.push_back(c);
    };
    auto slot = [&](CacheKind k, int layer, const std::string& nm, size_t bytes) {
      core::CacheSpec c;
      c.kind = k, c.layer = layer, c.name = nm, c.per_slot = bytes, c.rollback = RollbackMode::Replay;
      lay.specs.push_back(c);
    };
    const Precision kp = kv4 ? Precision::I4 : kv8 ? Precision::I8 : Precision::BF16;
    int pool = 0;
    for (int l = 0; l < nl(); l++) {  // nl(): with LOOP, the extra passes' virtual attention layers after the real ones
      if (is_linear(l)) continue;
      const int ls = loop_src(l);  // geometry of the layer a virtual one repeats (itself otherwise)
      const bool win = sandwich() && !global(ls) && window > 0;
      const CacheKind k = win ? CacheKind::PagedWindow : CacheKind::PagedKV;
      for (int side = 0; side < 2; side++)
        paged(k, l, "L" + std::to_string(l) + (side ? ".v" : ".k"), pool, side, layer_hkv(ls), layer_dh(ls), kp, kv8,
              win ? window : 0);
      pool++;
    }
    for (int i = 0; i < mtp; i++, pool++)  // the MTP layer's pool (same shape as the target's)
      for (int side = 0; side < 2; side++)
        paged(CacheKind::PagedKV, -1, side ? "mtp.v" : "mtp.k", pool, side, hkv, dh, kp, kv8);
    const int qp = qsa_planes(kv8);  // QSA index keys: extra KV planes of the target's geometry (8-bit or bf16, no KV4)
    for (int i = 0; i < qp; i++, pool++)
      for (int side = 0; side < 2; side++)
        paged(CacheKind::PagedIndex, -1, "qsa" + std::to_string(i) + (side ? ".v" : ".k"), pool, side, hkv, dh,
              kv8 ? Precision::I8 : Precision::BF16, kv8);
    if (ple_hist) slot(CacheKind::SlotFixed, -1, "ple", (size_t)ple_hist * hc * hidden * 2);
    for (int l = 0, i = 0; l < nl(); l++) {  // (LOOP: the virtual GDN layers' slots after the real ones)
      if (!is_linear(l)) continue;
      slot(CacheKind::SlotRecurrent, l, "gdn" + std::to_string(i) + ".conv", (size_t)(conv_k - 1) * conv_dim() * 2);
      slot(CacheKind::SlotRecurrent, l, "gdn" + std::to_string(i) + ".ssm", (size_t)lhv * ldv * ldk * (state_bf16 ? 2 : 4));
      i++;
    }
    return lay;
  }
  size_t kv_block_bytes(bool kv8, bool kv4 = false) const { return cache_layout(kv8, kv4).block_bytes(); }
  // QSA (Flash-Next): an indexer per attention layer (and the MTP layer's). qsa_topk groups of qsa_ratio tokens kept.
  bool qsa = false;
  int qsa_heads = 0, qsa_dim = 0, qsa_ratio = 0, qsa_topk = 0;
  int qsa_layers() const { return qsa ? attn_layers() + mtp : 0; }
  // The last position attended densely: a row at p sees (p + 1) / ratio complete groups, all kept while <= topk.
  int qsa_dense_end() const { return (qsa_topk + 1) * qsa_ratio - 1; }
  // Index-key storage per KV block and layer: raw keys [32][qsa_dim] and pooled keys [32 / ratio][qsa_dim], bf16,
  // packed in order (every layer's raw chunk, then every pooled chunk) into regions of one head plane's block bytes
  // U = KV_BLOCK * dh * elem; regions are (kc, head 0..hkv-1), (vc, heads) of extra KV "layers" (kv planes), so the
  // block allocator, prefix cache, preemption and SSD tier carry them with the KV. Returns (region, byte offset).
  std::vector<std::pair<int, size_t>> qsa_chunks(bool kv8) const {
    std::vector<std::pair<int, size_t>> out;
    if (!qsa) return out;
    const size_t U = (size_t)KV_BLOCK * dh * (kv8 ? 1 : 2), raw = (size_t)KV_BLOCK * qsa_dim * 2,
                 pool = (size_t)KV_BLOCK / qsa_ratio * qsa_dim * 2;
    int r = 0;
    size_t off = 0;
    for (int pass = 0; pass < 2; pass++)
      for (int i = 0; i < qsa_layers(); i++) {
        const size_t sz = pass ? pool : raw;
        if (off + sz > U) { r++; off = 0; }
        out.push_back({r, off});
        off += sz;
      }
    return out;
  }
  int qsa_planes(bool kv8) const {
    auto ch = qsa_chunks(kv8);
    return ch.empty() ? 0 : (ch.back().first + 1 + 2 * hkv - 1) / (2 * hkv);
  }
  std::vector<int> kind;
  int window = 0;
  float post_eps = 0, qk_scale = 1, out_mult = 1, softcap = 0;
  int attn_layers() const { int n = 0; for (int l = 0; l < nl(); l++) n += !is_linear(l); return n; }
  bool is_linear(int l) const { l = loop_src(l); return interval ? (l + 1) % interval != 0 : false; }
  // LOOP (Flash-Next recurrent depth, models/qwen4/loop.h): the core [loop_c0, loop_c1) runs loop_T times. Each extra
  // pass's layers are virtual layers layers + (p - 1) * (c1 - c0) + j (j = 0 .. c1 - c0 - 1) with their own caches:
  // attention pools after the real ones (before the MTP pool), GDN slots after the real ones. Off: loop_T = 1, nl() = layers.
  int loop_T = 1, loop_c0 = 0, loop_c1 = 0;
  std::string loop_dir;
  int loop_virt() const { return loop_T > 1 ? (loop_T - 1) * (loop_c1 - loop_c0) : 0; }
  int nl() const { return layers + loop_virt(); }
  int loop_src(int l) const { return l < layers || loop_T <= 1 ? l : loop_c0 + (l - layers) % (loop_c1 - loop_c0); }
  void loop_parse() {
    const char* d = knob::raw(KN::LOOP);
    if (!d || !*d) return;
    if (!qwen4 || qwen4_moe) bad_config("LOOP: the looped adapter is for Flash-Next (qwen4_exp) only");
    loop_dir = d;
    json::Value m;
    try {
      std::ifstream f(loop_dir + "/loop_adapter_mlx.json");
      if (!f) bad_config("LOOP: cannot read " + loop_dir + "/loop_adapter_mlx.json");
      std::stringstream ss;
      ss << f.rdbuf();
      m = json::parse(ss.str());
    } catch (std::exception& e) {
      bad_config(std::string("LOOP: loop_adapter_mlx.json: ") + e.what());
    }
    auto str = [&](const char* k, const char* want) {
      if (m.has(k) && m[k].s != want) bad_config(std::string("LOOP: ") + k + " = " + m[k].s + " (supported: " + want + ")");
    };
    if (!m.has("format") || m["format"].s != "mlx_serve_looped_qwen4_exp_v1") bad_config("LOOP: format is not mlx_serve_looped_qwen4_exp_v1");
    str("mixer_source", "core_exit");
    str("s_hat_mode", "mul_ref_rms");
    str("dtype", "bfloat16");
    if (m.has("delta_rms_match") && m["delta_rms_match"].type == json::Value::Bool && m["delta_rms_match"].b)
      bad_config("LOOP: delta_rms_match is not supported");
    if (m.has("loop_cd_omega") && m["loop_cd_omega"].n != 0) bad_config("LOOP: loop_cd_omega != 0 (LoopCD) is not supported");
    loop_T = m["num_passes"].i();
    loop_c0 = m["core_start"].i();
    loop_c1 = m["core_end"].i();
    if (m["hc_count"].i() != hc || m["hidden_size"].i() != hidden) bad_config("LOOP: hc_count / hidden_size differ from the model");
    if (loop_T < 2 || loop_T > 8) bad_config("LOOP: num_passes " + std::to_string(loop_T) + " (supported: 2..8; 1 = no adapter)");
    if (loop_c0 < 1 || loop_c1 > layers || loop_c0 >= loop_c1) bad_config("LOOP: core range");
    // the virtual layers' kinds repeat the core's (is_linear maps them back), and the PLE stays in the prelude
    for (int l : ple_ids) if (l >= loop_c0) bad_config("LOOP: a PLE layer inside or after the core");
  }
  float attn_scale(int d = 0) const { return gemma ? 1.f : qk_scale / sqrtf((float)(d ? d : dh)); }
  int layer_window(int l) const { return !kind.empty() && kind[l] == 1 ? window : 0; }
  int layer_rot(int l) const {  // Glimmer: NoPE global layers
    return glimmer ? (kind[l] == 1 ? dh : 0) : gemma ? (global(l) ? grot : dh) : rot;
  }
  int conv_dim() const { return 2 * lhk * ldk + lhv * ldv; }
  int gdn_proj() const { return conv_dim() + lhv * ldv + 2 * lhv; }
  int attn_proj() const { return hq * dh * 2 + 2 * hkv * dh; }
};

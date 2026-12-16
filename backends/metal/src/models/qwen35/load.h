// Loading a decoder layer and the MTP head, with the cross-tensor shape checks.
// Member definitions of Qwen35 (src/qwen35.h declares them; refactor P11c: moved out unchanged). Included by
// qwen35.h after the struct, not on its own.
#pragma once

inline void Qwen35::check_linear(const QLinear& q, const std::string& name, int n, int k) const {
  if ((n > 0 && q.N != n) || (n < 0 && q.N < -n) || (k && q.K != k)) {
    fprintf(stderr, "invalid checkpoint: %s is [%d, %d], the config needs [%s%d, %d]\n", name.c_str(), q.N, q.K,
            n < 0 ? ">= " : "", n < 0 ? -n : n, k);
    exit(1);
  }
}

inline void Qwen35::check_layer(const Checkpoint& ck, const std::string& p, const Layer& ly) const {
  const int H = cfg.hidden;
  check_linear(ly.out_proj, p + "out_proj/o_proj", H, 0);
  if (cfg.experts) check_linear(ly.gate_up, p + "mlp.shared_expert.gate_up", 0, H);
  else check_linear(ly.gate_up, p + "mlp.gate_up", 0, H), check_linear(ly.down, p + "mlp.down_proj", H, ly.gate_up.N / 2);
  if (cfg.experts) check_linear(ly.down, p + "mlp.shared_expert.down_proj", H, ly.gate_up.N / 2);
  if (cfg.experts) {  // the routed experts against the config the buffers are sized from (R02 audit): rlog holds E + 1
    // router columns (the shared gate last), egu_out 2 x moe_inter per pick, and routed ids index the stacks
    auto moe = [&](const MoeW& w, const char* what, int E, int N, int K) {
      if (w.E != E || w.N != N || w.K != K) {
        fprintf(stderr, "invalid checkpoint: %s%s is [%d, %d, %d], the config needs [%d, %d, %d]\n", p.c_str(), what, w.E,
                w.N, w.K, E, N, K);
        exit(1);
      }
    };
    moe(ly.router, "mlp.gate + shared_expert_gate", 1, cfg.experts + 1, H);
    moe(ly.egu, "mlp.switch_mlp.gate_proj + up_proj", cfg.experts, 2 * cfg.moe_inter, H);
    moe(ly.edown, "mlp.switch_mlp.down_proj", cfg.experts, H, cfg.moe_inter);
  }
  if (cfg.qwen4 || cfg.glimmer || cfg.gemma) {
    check_linear(ly.in_proj, p + "in_proj", 0, H);
    return;
  }
  // The Qwen3.5/3.6/3.8 hybrid: exact projections, state and norm sizes (n = elements of a vector tensor).
  auto numel = [&](const std::string& t, int64_t n) {
    auto& ti = ck.info(t);
    const size_t es = Checkpoint::dtype_size(ti.dtype);
    if (!es || ti.nbytes != (size_t)n * es) {
      fprintf(stderr, "invalid checkpoint: %s holds %zu bytes of %s, the config needs %lld values\n", t.c_str(), ti.nbytes,
              ti.dtype.c_str(), (long long)n);
      exit(1);
    }
  };
  numel(p + "input_layernorm.weight", H);
  numel(p + "post_attention_layernorm.weight", H);
  if (!cfg.experts) check_linear(ly.gate_up, p + "mlp.gate_up", 2 * cfg.inter, H);
  if (ly.linear) {
    const std::string a = p + "linear_attn.";
    check_linear(ly.in_proj, a + "in_proj", cfg.gdn_proj(), H);
    check_linear(ly.out_proj, a + "out_proj", H, cfg.lhv * cfg.ldv);
    numel(a + "conv1d.weight", (int64_t)cfg.conv_dim() * cfg.conv_k);
    numel(a + "A_log", cfg.lhv);
    numel(a + "dt_bias", cfg.lhv);
    numel(a + "norm.weight", cfg.ldv);
  } else {
    const std::string a = p + "self_attn.";
    check_linear(ly.in_proj, a + "q/k/v_proj", cfg.attn_proj(), H);
    check_linear(ly.out_proj, a + "o_proj", H, cfg.hq * cfg.dh);
    numel(a + "q_norm.weight", cfg.dh);
    numel(a + "k_norm.weight", cfg.dh);
  }
}

inline Layer Qwen35::load_layer(const Checkpoint& ck, const std::string& p, int l, bool ple_ok) {
  Layer ly;
  ly.linear = cfg.is_linear(l);
  ly.window = cfg.layer_window(l);
  ly.rot = cfg.layer_rot(l);
  ly.hkv = cfg.layer_hkv(l);
  ly.dh = cfg.layer_dh(l);
  ly.theta = cfg.gemma && cfg.global(l) ? cfg.gtheta : cfg.theta;
  if (cfg.qwen4) {  // hyper-connections instead of input norms; the PLE layer
    ly.ahc = load_hyper(ck, p + "attn_hyper_connection.", true);
    ly.mhc = load_hyper(ck, p + "mlp_hyper_connection.", true);
    if (ple_ok && std::find(cfg.ple_ids.begin(), cfg.ple_ids.end(), l) != cfg.ple_ids.end()) {
      const std::string q = p + "ple.";
      ly.ple = true;
      ly.ple_kv = load_qlinear_any(g, ck, {q + "key_proj", q + "value_proj"});
      ly.ple_nk = load_zc(ck, q + "norm_key.weight");
      ly.ple_nq = load_zc(ck, q + "norm_query.weight");
      ly.ple_nc = load_zc(ck, q + "norm_conv.weight");
      ly.ple_conv = ck.load(g, q + "conv1d.weight");
      ngram.init(ck.config.has("text_config") ? ck.config["text_config"] : ck.config, ck,
                 q + "ple_embedding.layer_multipliers", (int)(std::find(cfg.ple_ids.begin(), cfg.ple_ids.end(), l) - cfg.ple_ids.begin()));
      fprintf(stderr, "loading the PLE n-gram table...\n");
      ple_table.load(g, ck, q + "ple_embedding.ngram_embedding.shards.", &ngram);
    }
  } else if (cfg.gemma) {  // plain (not centered) sandwich norms, a GELU MLP below, and a per-layer output scalar
    ly.in_norm = ck.load(g, p + "input_layernorm.weight");
    ly.post_attn_norm = ck.load(g, p + "post_attention_layernorm.weight");
    ly.post_norm = ck.load(g, p + "pre_feedforward_layernorm.weight");
    ly.post_ffn_norm = ck.load(g, p + "post_feedforward_layernorm.weight");
    uint16_t sc = 0;
    ck.need_dtype(p + "layer_scalar", "BF16");
    ck.read_into(ck.info(p + "layer_scalar"), &sc, sizeof sc);
    ly.scalar = bf16_to_f(sc);
  } else if (cfg.glimmer) {  // centered norms: out = norm(x) * (1 + w)
    ly.in_norm = load_norm(ck, p + "input_layernorm.weight", 1.f);
    ly.post_attn_norm = load_norm(ck, p + "post_attention_layernorm.weight", 1.f);
    ly.post_norm = load_norm(ck, p + "pre_feedforward_layernorm.weight", 1.f);
    ly.post_ffn_norm = load_norm(ck, p + "post_feedforward_layernorm.weight", 1.f);
  } else {
    ly.in_norm = ck.load(g, p + "input_layernorm.weight");
    ly.post_norm = ck.load(g, p + "post_attention_layernorm.weight");
  }
  if (cfg.experts) {
    ly.gate_up = load_qlinear_any(g, ck, {p + "mlp.shared_expert.gate_proj", p + "mlp.shared_expert.up_proj"}, 0, false, !cfg.qwen4);
    ly.down = load_qlinear_any(g, ck, {p + "mlp.shared_expert.down_proj"}, 0, false, !cfg.qwen4);
    if (ck.info(p + "mlp.gate.weight").dtype == "BF16") ly.router = load_router16(ck, p + "mlp.");
    else ly.router = load_moe(g, ck, {p + "mlp.gate", p + "mlp.shared_expert_gate"});
    const formats::GgufQwen4Source* gn = ck.gguf_native();
    const std::string sw = p + "mlp.switch_mlp.";
    if (gn && (gn->native_has(sw + "gate_proj.weight") || gn->native_has(sw + "down_proj.weight"))) {
      // GGUF_NATIVE: the stored blocks (both stacks, or neither: the native MoE launches read both)
      if (!gn->native_has(sw + "gate_proj.weight") || !gn->native_has(sw + "up_proj.weight") || !gn->native_has(sw + "down_proj.weight")) {
        fprintf(stderr, "GGUF_NATIVE: %s: some routed-expert stacks have no native kernel; unset GGUF_NATIVE for this file\n", p.c_str());
        exit(1);
      }
      ly.egu = load_moe_native(g, *gn, {sw + "gate_proj", sw + "up_proj"});
      ly.edown = load_moe_native(g, *gn, {sw + "down_proj"});
    } else if (const formats::Qwen4HfSource* nv = gn ? nullptr : ck.nv_native();
               nv && (nv->native_has(sw + "gate_proj.weight") || nv->native_has(sw + "down_proj.weight"))) {
      // NVIDIA NVFP4 routed experts, read natively (kernels/moe/gguf_dec.h type 100 on the GGUF_NATIVE launches)
      if (!nv->native_has(sw + "gate_proj.weight") || !nv->native_has(sw + "up_proj.weight") || !nv->native_has(sw + "down_proj.weight")) {
        fprintf(stderr, "NVFP4: %s: the routed experts are not all NVFP4\n", p.c_str());
        exit(1);
      }
      ly.egu = load_moe_native(g, *nv, {sw + "gate_proj", sw + "up_proj"});
      ly.edown = load_moe_native(g, *nv, {sw + "down_proj"});
    } else {
      ly.egu = load_moe(g, ck, {sw + "gate_proj", sw + "up_proj"});
      ly.edown = load_moe(g, ck, {sw + "down_proj"});
    }
  } else {
    ly.gate_up = load_qlinear_w(g, ck, {p + "mlp.gate_proj", p + "mlp.up_proj"});
    ly.down = load_qlinear_w(g, ck, {p + "mlp.down_proj"});
  }
  if (ly.linear) {
    std::string a = p + "linear_attn.";
    ly.in_proj = load_qlinear_any(g, ck, {a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_b", a + "in_proj_a"}, 0, false, !cfg.qwen4, cfg.qwen4);
    ly.out_proj = load_qlinear_any(g, ck, {a + "out_proj"}, 0, false, !cfg.qwen4, cfg.qwen4);
    ly.conv_w = ck.load(g, a + "conv1d.weight");
    ly.A_log = ck.load_bf16(g, a + "A_log");
    ly.dt_bias = ck.load(g, a + "dt_bias");
    ly.gdn_norm = ck.load(g, a + "norm.weight");
  } else {
    std::string a = p + "self_attn.";
    if (cfg.gemma) {  // [q | k | v] without an output gate; global layers have no v_proj (V = the K projection)
      ly.gated = false;
      ly.k_eq_v = cfg.k_eq_v && cfg.global(l);
      if (ly.k_eq_v) ly.in_proj = load_qlinear_w(g, ck, {a + "q_proj", a + "k_proj"});
      else ly.in_proj = load_qlinear_w(g, ck, {a + "q_proj", a + "k_proj", a + "v_proj"});
      ly.q_norm = ck.load(g, a + "q_norm.weight");
      ly.k_norm = ck.load(g, a + "k_norm.weight");
    } else if (cfg.glimmer) {  // [q | gate | k | v], q and gate interleaved per head as in Qwen's gated q_proj
      ly.in_proj = load_qlinear_w(g, ck, {a + "q_proj", a + "gate_proj", a + "k_proj", a + "v_proj"});
      interleave_heads(ly.in_proj, cfg.hq, cfg.dh);
      ly.q_norm = const_buf(cfg.dh, 1.f);  // scaleless qk-norm; qk_scale_factor is in attn_scale()
      ly.k_norm = const_buf(cfg.dh, 1.f);
    } else if (cfg.qwen4) {  // Qwen3.5 gated attention with zero-centred q/k norms, plus the QSA indexer
      const std::string ix = a + "indexer.";
      // FN_FUSE_IPROJ (default on): the QSA index projection as extra rows of in_proj when that needs no widening
      // (q/k/v and the indexer both plain 4-bit g64, or both widened to 8-bit): one GEMM per attention layer.
      bool fuse = false;
      if (cfg.qsa && ck.has(ix + "index_qk_proj.weight") && knob::i(KN::FN_FUSE_IPROJ)) {
        auto plain = [&](const std::vector<std::string>& v) {
          for (auto& p : v) { auto q = qspec(ck, p); if (q.bits != 4 || q.gs != 64) return false; }
          return true;
        };
        const bool p1 = plain({a + "q_proj", a + "k_proj", a + "v_proj"}), p2 = plain({ix + "index_qk_proj"});
        fuse = p1 == p2 && (p1 || !(knob::on(KN::Q4_NATIVE56)));
      }
      if (fuse) ly.in_proj = load_qlinear_any(g, ck, {a + "q_proj", a + "k_proj", a + "v_proj", ix + "index_qk_proj"}, 0, false, false, true);
      else ly.in_proj = load_qlinear_any(g, ck, {a + "q_proj", a + "k_proj", a + "v_proj"}, 0, false, false, true);
      ly.q_norm = load_norm(ck, a + "q_norm.weight", cfg.norm_folded ? 0.f : 1.f);
      ly.k_norm = load_norm(ck, a + "k_norm.weight", cfg.norm_folded ? 0.f : 1.f);
      if (cfg.qsa) {
        if (!ck.has(ix + "index_qk_proj.weight")) { fprintf(stderr, "QSA: %sindex_qk_proj missing\n", ix.c_str()); exit(1); }
        if (fuse) {  // a row view of in_proj (only its shape is used: the GEMM is in_proj's)
          ly.iproj_fused = ly.in_proj.N - (cfg.qsa_heads + 1) * cfg.qsa_dim;
          ly.iproj = rows_of(ly.in_proj, ly.iproj_fused, (cfg.qsa_heads + 1) * cfg.qsa_dim);
        } else {
          ly.iproj = load_qlinear_any(g, ck, {ix + "index_qk_proj"}, 0, false, false, true);
        }
        ly.iqn = load_zc(ck, ix + "q_layernorm.weight");
        ly.ikn = load_zc(ck, ix + "k_layernorm.weight");
        ly.has_qsa = true;
      }
    } else {
      ly.in_proj = load_qlinear_w(g, ck, {a + "q_proj", a + "k_proj", a + "v_proj"}, !cfg.qwen4);
      ly.q_norm = ck.load(g, a + "q_norm.weight");
      ly.k_norm = ck.load(g, a + "k_norm.weight");
    }
    ly.out_proj = load_qlinear_any(g, ck, {a + "o_proj"}, 0, false, !cfg.qwen4, cfg.qwen4);
    ly.proj = ly.in_proj.N;
  }
  check_layer(ck, p, ly);
  return ly;
}

inline void Qwen35::load_mtp(const Checkpoint& ck, const std::string& P, int na) {
  std::string mp;
  for (const std::string& c : {std::string("mtp."), P + "mtp.", P + "model.mtp.", std::string("model.mtp.")})
    if (ck.has(c + "fc_embedding.weight")) { mp = c; break; }
  if (mp.empty()) { fprintf(stderr, "MTP: no mtp.* tensors in the checkpoint\n"); exit(1); }
  int la = 0;
  while (la < cfg.layers && cfg.is_linear(la)) la++;  // an attention layer's index for the per-layer config
  auto h = std::make_unique<spec::MtpHead>();
  h->ly = load_layer(ck, mp + "layers.0.", la, false);
  h->ly.idx = na;
  h->mixer = load_hyper(ck, mp + "hyper_connection_mixer.", false);
  h->fc_e = load_qlinear_any(g, ck, {mp + "fc_embedding"});
  h->fc_h = load_qlinear_any(g, ck, {mp + "fc_hidden"});
  h->norm_e = ck.load(g, mp + "pre_fc_norm_embedding.weight");
  h->norm_h = ck.load(g, mp + "pre_fc_norm_hidden.weight");
  mtp_head = std::move(h);
  fprintf(stderr, "MTP head loaded from %s* (KV pool %d)\n", mp.c_str(), na);
}

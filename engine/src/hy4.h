// Hy4-flash (tencent hy_v4_flash, TensorFold/Hy4-flash-MLX-4bit-MTP) in inferd: the model file (branch hy4flash,
// 20 Nov 2026). Written against the planned op interfaces (src/ops/: LatentMqa, Indexer = KeyPool + IndexScore + TopK,
// Ihc, MoeOp, HashedEmbedding) and the cache taxonomy of refactor/01-model-runtime.md §2.2:
//   PagedLatent 576 x every layer (sparse layers: 12; the 30 SWA layers too until they get a SlotRing of 511 + block),
//   PagedPooled r = 4 index keys x 12 (f32 group keys; f32 token keys until a group closes),
//   Derived: Engram n-gram hashes (the last 2 ids), None: the 4 iHC streams (f32, per step).
// Exact by default: fp32 streams / scores / probabilities / router / indexer / pooling / Engram / lm_head;
// bf16 only at the inputs of the quantized linears (MLX qmm and qmv), as Tencent's bf16 runtime.
//
// Architecture (config.json text_config): 42 layers, hidden 3072, vocab 120832; sandwich norms; iHC (4 streams,
// magnitude 2); gated MLA with learnable sinks in every layer (q_lora 1024, kv_lora 512, qk 192 nope + 64 rope, v 256):
// 12 sparse layers (32 heads, rope theta 1e7, compressed indexer: 16 x 128, r = 4, group top 512, dense while the
// context is <= 2048) and 30 sliding-window layers (64 heads, theta 1e4, window 512 incl. self); Engram at 0-based
// layers 1, 11, 21, 31 (config ids 1-based); layer 0 dense MLP 13824, then LatentMoE 512 x top 16 (latent 1536).
#pragma once
#include <dispatch/dispatch.h>
#include <memory>
#include "ops/engram.h"
#include "ops/ops.h"
#include "core/config.h"

struct Hy4 {
  Gpu& g;
  ops::OpCtx c;
  // config
  int D = 3072, V = 120832, L = 42, H = 32, Hswa = 64, window = 512, first_dense = 1, inter = 13824;
  float eps = 1e-5f, hc_eps = 1e-6f, hc_mag = 2.f;
  double theta_sparse = 1e7, theta_swa = 1e4;
  int pad_id = 120002, image_id = 120120, video_id = 120124;
  std::vector<bool> sparse, moe;
  std::vector<int> engram_of;  // config id (1-based) per 0-based layer, or 0
  json::Value cfg;

  struct Layer {
    bool sparse = false, moe = false;
    ops::IhcWeights ahc, fhc;
    BufRef in_norm, post_norm;
    ops::LatentWeights at;
    ops::IndexWeights ix;
    ops::QW gate, up, down;  // dense MLP (layer 0)
    BufRef fc2_norm;
    ops::MoeWeights mo;
    // Engram (GPU half)
    ops::QW e_v, e_k[4];
    BufRef e_vb, e_kb, e_gamma, e_sc, e_nk, e_nq;  // e_kb / e_sc / e_nk / e_nq: 4 planes of D
  };
  ops::QW embed, lm_head;
  BufRef final_norm;
  ops::IhcWeights head_hc;
  std::vector<std::unique_ptr<ops::HashedEmbedding>> engram;  // per layer (null when none)

  ops::Ihc ihc;
  ops::LatentMqa lmqa;
  ops::Indexer idx;
  ops::MoeOp moe_op;
  ops::StepDev st;
  BufRef inv_sparse, inv_swa;  // rope inverse frequencies (32 each)
  BufRef xc, xn, br, post, mlp_g, mlp_u, mlp_a, mlp_d, ev, ek;
  BufRef head_h, head_hn, head_lg;
  double engram_s = 0;
  dispatch_group_t pf_group = nullptr;
  // Asynchronous page-in of every Engram layer's rows for this step (HY_ENGRAM_PREFETCH=0 off).
  void prefetch_engram(const std::vector<ops::SeqWork>& w) {
    static const bool on = knob::on(KN::HY_ENGRAM_PREFETCH);
    if (!on) return;
    if (!pf_group) pf_group = dispatch_group_create();
    dispatch_group_wait(pf_group, DISPATCH_TIME_FOREVER);
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (auto& e : engram) {
      if (!e) continue;
      const ops::HashedEmbedding* he = e.get();
      for (auto& sw : w) {
        const int* t = sw.toks->data();
        for (int p = sw.p0; p < sw.p0 + sw.n; p += 16) {
          const int p1 = std::min(p + 16, sw.p0 + sw.n);
          dispatch_group_async(pf_group, q, ^{
            for (int pp = p; pp < p1; pp++) he->prefetch(t, pp);
          });
        }
      }
    }
  }  // host time in Engram lookups (row reads from the mmapped tables)
  const Checkpoint* ck = nullptr;

  Hy4(Gpu& g, const Checkpoint& ckp) : g(g), c(g), ck(&ckp) {
    const json::Value& cf = ckp.config.has("text_config") ? ckp.config["text_config"] : ckp.config;
    cfg = cf;
    D = (int)cf["hidden_size"].n;
    V = (int)cf["vocab_size"].n;
    L = (int)cf["num_hidden_layers"].n;
    H = (int)cf["num_attention_heads"].n;
    Hswa = (int)cf["swa_num_attention_heads"].n;
    window = (int)cf["sliding_window"].n;
    inter = (int)cf["intermediate_size"].n;
    eps = (float)cf["rms_norm_eps"].n;
    hc_eps = (float)cf["hc_eps"].n;
    hc_mag = (float)cf["hc_magnitude"].n;
    pad_id = (int)cf["engram_pad_id"].n;
    if (ckp.config.has("image_token_id")) image_id = (int)ckp.config["image_token_id"].n;
    if (ckp.config.has("video_token_id")) video_id = (int)ckp.config["video_token_id"].n;
    auto need = [&](bool ok, const char* what) {
      if (!ok) { fprintf(stderr, "hy4: unsupported config: %s\n", what); exit(1); }
    };
    need((int)cf["hc_mult"].n == 4, "hc_mult 4");
    need((int)cf["q_lora_rank"].n == 1024 && (int)cf["kv_lora_rank"].n == 512, "q_lora 1024, kv_lora 512");
    need((int)cf["qk_nope_head_dim"].n == 192 && (int)cf["qk_rope_head_dim"].n == 64 && (int)cf["v_head_dim"].n == 256,
         "qk 192 + 64, v 256");
    need((int)cf["swa_qk_nope_head_dim"].n == 192 && (int)cf["swa_qk_rope_head_dim"].n == 64 &&
             (int)cf["swa_v_head_dim"].n == 256, "SWA qk 192 + 64, v 256");
    need((int)cf["compressed_indexer_compress_ratio"].n == 4 && (int)cf["compressed_indexer_num_attention_heads"].n == 16 &&
             (int)cf["compressed_indexer_head_dim"].n == 128 && (int)cf["compressed_indexer_group_topk"].n == 512 &&
             (int)cf["compressed_indexer_candidate_topk"].n == 2048 &&
             cf["compressed_indexer_key_pooling"].s == "gated", "compressed indexer r 4, 16 x 128, group top 512, gated");
    need((int)cf["n_group"].n == 1 && cf["norm_topk_prob"].b && cf["moe_router_use_sigmoid"].b, "router: sigmoid, 1 group, renormalised");
    need((int)cf["engram_max_ngram_size"].n == 3 && cf["engram_fp8_embedding"].b, "Engram 2-3-grams, fp8 rows");
    need(D <= 4096, "hidden <= 4096 (router kernel)");
    // rope tables: per attention type, as the config names them (legacy "deepseek_sparse_attention" = indexed)
    const json::Value& rp = cf["rope_parameters"];
    for (auto& [k, v] : rp.o) {
      need(v["rope_type"].s == "default", "default rope");
      if (k == "sliding_attention") theta_swa = v["rope_theta"].n;
      else theta_sparse = v["rope_theta"].n;
    }
    first_dense = (int)cf["first_k_dense_replace"].n;
    sparse.resize(L);
    moe.resize(L);
    engram_of.assign(L, 0);
    for (int i = 0; i < L; i++) {
      sparse[i] = cf["layer_types"][i].s != "sliding_attention";
      moe[i] = cf["mlp_layer_types"][i].s == "sparse";
    }
    for (auto& v : cf["engram_layer_ids"].a) engram_of[(int)v.n - 1] = (int)v.n;  // config ids are 1-based

    lmqa.sp = ops::LatentSpec{D, H, 1024, 192, 64, 256, 512, 1.f / sqrtf(256.f), eps};
    idx.sp = ops::IndexSpec{};
    idx.sp.eps = eps;
    moe_op.sp = ops::MoeSpec{D, (int)cf["n_routed_experts"].n, (int)cf["num_experts_per_tok"].n,
                             (int)cf["moe_intermediate_size"].n, (int)cf["routed_expert_hidden_size"].n,
                             (float)cf["routed_scaling_factor"].n, (float)cf["swiglu_limit"].n, eps};
    need(moe_op.sp.E <= 512 && moe_op.sp.K <= 32, "experts <= 512, top-k <= 32");
    ihc.sp = ops::IhcSpec{D, eps, hc_eps, hc_mag};

    embed = ops::load_qw(c, ckp, "model.embed_tokens");
    lm_head = ops::load_qw(c, ckp, "lm_head");
    final_norm = ops::load_b16(c, ckp, "model.norm.weight");
    head_hc.fn = ops::load_f32(c, ckp, "model.hc_head.hc_head_fn");
    head_hc.base = ops::load_f32(c, ckp, "model.hc_head.hc_head_base");
    head_hc.scale = ops::load_f32(c, ckp, "model.hc_head.hc_head_scale");
    auto inv = [&](double th) {
      auto f = ops::rope_inv_freq(th, 64);
      BufRef b = c.scratch(f.size() * 4);
      memcpy(b.ptr<char>(), f.data(), f.size() * 4);
      return b;
    };
    inv_sparse = inv(theta_sparse);
    inv_swa = inv(theta_swa);
    engram.resize(L);
    for (int i = 0; i < L; i++)
      if (engram_of[i]) {
        ops::EngramSpec es;
        es.layer_id = engram_of[i];
        es.heads = 2 * (int)cf["engram_n_head_per_ngram"].n;
        es.per_ngram = (int)cf["engram_n_head_per_ngram"].n;
        es.head_dim = (int)cf["engram_n_embed_per_ngram"].n / es.per_ngram;
        es.pad_id = pad_id, es.image_id = image_id, es.video_id = video_id;
        es.seed = (int)cf["engram_seed"].n;
        std::vector<int64_t> primes;
        for (auto& order : cf["engram_layer_head_vocab_sizes"][std::to_string(engram_of[i])].a)
          for (auto& p : order.a) primes.push_back((int64_t)p.n);
        engram[i] = std::make_unique<ops::HashedEmbedding>(ckp, "model.layers." + std::to_string(i) + ".engram_layer.", es, primes);
      }
  }

  Layer load_layer(int i) {
    const Checkpoint& k = *ck;
    Layer y;
    const std::string p = "model.layers." + std::to_string(i) + ".";
    y.sparse = sparse[i];
    y.moe = moe[i];
    auto hc = [&](const std::string& n) {
      ops::IhcWeights w;
      w.fn = ops::load_f32(c, k, p + n + ".hc_pre.hc_fn");
      w.base = ops::load_f32(c, k, p + n + ".hc_pre.hc_base");
      w.scale = ops::load_f32(c, k, p + n + ".hc_pre.hc_scale");
      return w;
    };
    y.ahc = hc("hc_attn_layer");
    y.fhc = hc("hc_mlp_layer");
    y.in_norm = ops::load_b16(c, k, p + "input_layernorm.weight");
    y.post_norm = ops::load_b16(c, k, p + "post_attention_layernorm.weight");
    const std::string a = p + "self_attn.";
    y.at.q_a = ops::load_qw(c, k, a + "q_a_proj");
    y.at.q_b = ops::load_qw(c, k, a + "q_b_proj");
    y.at.kv_a = ops::load_qw(c, k, a + "kv_a_proj_with_mqa");
    y.at.kv_b = ops::load_qw(c, k, a + "kv_b_proj");
    y.at.gate = ops::load_qw(c, k, a + "linear_gate");
    y.at.o = ops::load_qw(c, k, a + "o_proj");
    y.at.q_a_norm = ops::load_b16(c, k, a + "q_a_layernorm.weight");
    y.at.kv_a_norm = ops::load_b16(c, k, a + "kv_a_layernorm.weight");
    y.at.post_norm = ops::load_b16(c, k, a + "post_proj_norm.weight");
    y.at.sinks = ops::load_f32(c, k, a + "learnable_sink_param");
    if (y.at.kv_b.f.bits != 4) k.reject(a + "kv_b_proj.weight", "the absorbed MLA kernels read 4-bit kv_b only");
    if (y.sparse) {
      const std::string x = a + "compressed_indexer.";
      y.ix.q = ops::load_qw(c, k, x + "query_projection");
      y.ix.w = ops::load_qw(c, k, x + "head_weight_projection");
      y.ix.k = ops::load_qw(c, k, x + "token_key_projection");
      y.ix.tk_norm = ops::load_b16(c, k, x + "token_key_norm.weight");
      y.ix.Wv = ops::load_f32(c, k, x + "key_value_projection.weight");
      y.ix.Wg = ops::load_f32(c, k, x + "key_gate_projection.weight");
      y.ix.ape = ops::load_f32(c, k, x + "intra_group_ape");
      y.ix.key_norm = ops::load_f32(c, k, x + "key_norm.weight");
    }
    const std::string m = p + "mlp.";
    if (y.moe) {
      y.mo.router = ops::load_b16(c, k, m + "gate.weight");
      y.mo.bias = ops::load_f32(c, k, m + "gate.e_score_correction_bias");
      y.mo.gu = ops::load_qw(c, k, m + "experts.gate_up_proj");
      y.mo.dn = ops::load_qw(c, k, m + "experts.down_proj");
      y.mo.sh_g = ops::load_qw(c, k, m + "shared_experts.gate_proj");
      y.mo.sh_u = ops::load_qw(c, k, m + "shared_experts.up_proj");
      y.mo.sh_d = ops::load_qw(c, k, m + "shared_experts.down_proj");
      y.mo.lat_dn = ops::load_qw(c, k, m + "routed_expert_down_proj");
      y.mo.lat_up = ops::load_qw(c, k, m + "routed_expert_up_proj");
      y.mo.norm = ops::load_b16(c, k, m + "combine_output_norm.weight");
    } else {
      y.gate = ops::load_qw(c, k, m + "gate_proj");
      y.up = ops::load_qw(c, k, m + "up_proj");
      y.down = ops::load_qw(c, k, m + "down_proj");
      y.fc2_norm = ops::load_b16(c, k, m + "post_fc2_norm.weight");
    }
    if (engram_of[i]) {
      const std::string e = p + "engram_layer.";
      y.e_v = ops::load_qw(c, k, e + "value_proj");
      y.e_vb = ops::load_b16(c, k, e + "value_proj.bias");
      y.e_gamma = ops::load_b16(c, k, e + "unified_pre_gamma");
      y.e_kb = c.alloc((size_t)4 * D * 2), y.e_sc = c.alloc((size_t)4 * D * 2);
      y.e_nk = c.alloc((size_t)4 * D * 2), y.e_nq = c.alloc((size_t)4 * D * 2);
      for (int s = 0; s < 4; s++) {
        const std::string ss = std::to_string(s);
        y.e_k[s] = ops::load_qw(c, k, e + "key_projs." + ss);
        auto cp = [&](const BufRef& dst, const std::string& n) {
          BufRef t = ops::load_b16(c, k, n);
          memcpy(dst.ptr<char>() + (size_t)s * D * 2, t.ptr<char>(), (size_t)D * 2);
        };
        cp(y.e_kb, e + "key_projs." + ss + ".bias");
        cp(y.e_sc, e + "unified_per_hc_scales." + ss);
        cp(y.e_nk, e + "norm_key." + ss + ".weight");
        cp(y.e_nq, e + "norm_query." + ss + ".weight");
      }
    }
    return y;
  }

  // Scratch for steps of up to `rows` rows and `seqs` sequences with contexts up to `max_ctx` positions.
  int maxR = 0;
  bool pf_seq = true;  // HY_PF_SEQ
  bool mid_dec = true;  // HY_MID_DEC
  void reserve(int rows, int seqs, int max_ctx) {
    maxR = rows;
    pf_seq = knob::on(KN::HY_PF_SEQ);
    mid_dec = knob::on(KN::HY_MID_DEC);
    const int nb = (max_ctx + 31) / 32;
    st.reserve(c, rows, seqs, nb);
    lmqa.reserve(c, rows, std::max(H, Hswa));
    lmqa.idx_group_topk = idx.sp.group_topk;
    lmqa.reserve_decode(c, H, Hswa, window, std::min(max_ctx, 4 * idx.sp.group_topk));
    idx.reserve(c, rows, max_ctx);
    // Prefill-sized steps (>= 16 rows, where the q absorb also switches to its GEMM) run the attention with chunks of
    // HY_PF_C (256; 0: the decode chunk) keys: 8x / 4x fewer partials to write and merge than the decode chunks of
    // 32 / 64 (2k prefill 1,671 -> 1,938 tok/s, 16k 1,455 -> 1,712; hy4-pf 22 Nov). Decode and verify rows (< 16)
    // keep the decode chunk; prefill rows get other bits than decode rows.
    if (static const int pfc = knob::i(KN::HY_PF_C, 256); pfc > 0 && !knob::raw(KN::LMQA_PF_C))
      for (auto* dk : {lmqa.dec_sp.get(), lmqa.dec_sw.get()})
        if (dk) dk->route.big_min = knob::i(KN::HY_PF_MIN, 16), dk->route.big_c = pfc;
    moe_op.reserve(c, rows);
    moe_op.reserve_gpu(c);
    moe_op.reserve_sorted(c);
    moe_op.reserve_m1(c, nullptr);
    ihc.reserve(c, std::min(rows, 64));
    ihc.fuse = knob::on(KN::HY_HC_FUSE);
    ops::qmvm_cfg.on = knob::on(KN::HY_QMVM);
    if (const char* q = knob::raw(KN::HY_QMVM_SHAPE)) sscanf(q, "%d,%d", &ops::qmvm_cfg.rps, &ops::qmvm_cfg.nsg);
    ops::qmvm_cfg.max = knob::i(KN::HY_QMVM_MAX, 64);
    ops::qmvm_cfg.ysplit = knob::i(KN::HY_QMVM_YSPLIT, 3);
    ops::qmvm_cfg.mps = knob::i(KN::HY_QMVM_MPS, 2);
    // Mid-M defaults (hy4-scale L3d, m1r4y2): qmvm and m1 to 64 rows, 2-row groups split over grid y from 3 rows, 4 x 4 on
    // split steps (B=1 keeps 2 x 4). B = 8 / 16: 54.3 / 101.6 -> 49.6 / 83.2 ms a step; every row keeps its B = 1 bits.
    {
      const char* q = knob::raw(KN::HY_QMVM_YSHAPE);
      sscanf(q ? q : "4,4", "%d,%d", &ops::qmvm_cfg.yrps, &ops::qmvm_cfg.ynsg);
    }
    const size_t R = rows;
    xc = c.scratch(R * D * 4), xn = c.scratch(R * D * 2), br = c.scratch(R * D * 2), post = c.scratch(R * 16);
    mlp_g = c.scratch(R * inter * 2), mlp_u = c.scratch(R * inter * 2), mlp_a = c.scratch(R * inter * 2);
    mlp_d = c.scratch(R * D * 2);
    ev = c.scratch(R * D * 2), ek = c.scratch(R * 4 * D * 2);
    ebl.assign(L, BufRef());
    for (int i = 0; i < L; i++)
      if (engram[i]) ebl[i] = c.scratch(R * 1536 * 2);
    int ne = 0;
    for (int i = 0; i < L; i++) ne += engram[i] != nullptr;
    ehl.resize((size_t)ne * R * 1536);
    head_h = c.scratch(R * D * 4), head_hn = c.scratch(R * D * 4), head_lg = c.scratch(R * (size_t)V * 4);
  }
  // Engram rows of every Engram layer for the step's rows, looked up on the host before the step is encoded (they
  // depend only on the token ids), so a step needs no host sync between layers: bf16 into ebl[layer].
  std::vector<BufRef> ebl;
  std::vector<float> ehl;
  void lookup_engram(const std::vector<int>& lis, const std::vector<ops::SeqWork>& work) {
    if (lis.empty()) return;
    if (pf_group) dispatch_group_wait(pf_group, DISPATCH_TIME_FOREVER);
    const int R = st.R, nl = (int)lis.size();
    const ops::SeqWork* wp = work.data();
    const int *rs = st.h_rseq.data(), *rp = st.h_rpos.data(), *lp = lis.data();
    float* out = ehl.data();
    const ops::HashedEmbedding* const* hes = nullptr;
    std::vector<const ops::HashedEmbedding*> hv(nl);
    for (int k = 0; k < nl; k++) hv[k] = engram[lis[k]].get();
    hes = hv.data();
    const double te = ops::OpCtx::wall();
    dispatch_apply((size_t)R * nl, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
      const int k = (int)(i / R), r = (int)(i % R);
      hes[k]->lookup(wp[rs[r]].toks->data(), rp[r], out + ((size_t)k * R + r) * 1536);
    });
    engram_s += ops::OpCtx::wall() - te;
    for (int k = 0; k < nl; k++) {
      uint16_t* d = ebl[lp[k]].ptr<uint16_t>();
      const float* f = out + (size_t)k * R * 1536;
      for (size_t i = 0; i < (size_t)R * 1536; i++) d[i] = ops::f_to_bf16(f[i]);
    }
  }

  // Caches of one layer: latent rows [blocks * 32][576] bf16; sparse layers: token keys [blocks * 32][128] f32 and
  // pooled group keys [blocks * 8][128] f32.
  struct LayerCache { BufRef lat, tk, gk; };
  LayerCache alloc_cache(int blocks, bool sp) {
    LayerCache lc;
    lc.lat = c.scratch((size_t)blocks * 32 * 576 * 2);
    if (sp) lc.tk = c.scratch((size_t)blocks * 32 * 128 * 4), lc.gk = c.scratch((size_t)blocks * 8 * 128 * 4);
    return lc;
  }

  // Embedding of the step's rows into X [R][4][D] f32 (rows in step order).
  void embed_enc(Enc& e, const BufRef& X) {
    HyEw a{st.R, D, 0, 0, 0};
    e.k("hy_embed4").buf(0, st.tok).buf(1, embed.q.wq).buf(2, embed.q.s).buf(3, embed.q.b).buf(4, X).args(5, a);
    e.threads(S3(D, st.R), S3(256));
  }
  void embed_rows(const BufRef& X) {
    c.run([&](Enc& e) { embed_enc(e, X); });
  }

  // One layer over the current step (st filled): X [R][4][D] f32, the layer's caches.
  static bool host_moe() { static const bool h = knob::on(KN::HY_HOST_MOE); return h; }
  // One layer over the current step (st filled), standalone: Engram rows looked up here (host sync), its own command
  // buffer(s). Used by the layer-streaming forward and the host-MoE experiment; step() encodes every layer into one.
  void layer(int li, const Layer& y, const BufRef& X, const LayerCache& lc, const std::vector<ops::SeqWork>& work) {
    if (engram[li]) {
      c.sync();  // the previous step's command buffer may still read the Engram rows
      lookup_engram({li}, work);
    }
    c.label = "attn";
    c.run([&](Enc& e) { layer_enc(e, li, y, X, lc, work); }, !y.moe || !host_moe());
    if (y.moe && host_moe()) {
      c.label = "moe";
      c.run([&](Enc& e) {
        moe_op.experts(g, e, y.mo, st.R, br);
        ihc.post(e, X, br, post, st.R);
      });
    }
  }
  // The layer's kernels into e (Engram rows already in ebl[li]). With HY_HOST_MOE the MoE stops after the router.
  // pend_in: the previous layer left its last hc_post pending (its output in br, coefficients in post), to be fused into
  // this layer's first pre; defer_out: leave this layer's last hc_post pending the same way (only inside one encoder,
  // and only when the caller fuses it next). Both need ihc.fusable(R).
  void layer_enc(Enc& e, int li, const Layer& y, const BufRef& X, const LayerCache& lc, const std::vector<ops::SeqWork>& work,
                 bool pend_in = false, bool defer_out = false) {
    const int R = st.R;
    const bool fz = ihc.fusable(R);
    if (!fz) pend_in = false;  // the previous layer deferred nothing (fusable depends on R only)
    else if (pend_in && engram[li]) ihc.post(e, X, br, post, R), pend_in = false;  // Engram mixes into X first
    auto end_post = [&] { if (!(defer_out && fz)) ihc.post(e, X, br, post, R); };
    const bool gpu_moe = !host_moe();  // <= HY_M1_MAX rows (64): m1 pick slots; larger: GPU-sorted + gathered qmm
    const int Hl = y.sparse ? H : Hswa;
    {
      int mn = 0;
      for (auto& w : work) mn = std::max(mn, w.n);
      lmqa.seq_rows = pf_seq ? mn : -1;
      // The mid-M row-kernel routes (9 .. HY_QMVM_MAX / HY_M1_MAX rows) are for decode-shaped steps: every sequence has
      // <= 8 rows. A step holding a longer piece of one sequence (a short prompt, a prompt tail of 9 .. 64 rows) keeps
      // the old 8-row limit: its rows keep their bits, and it does not crawl through the row kernels (a 36-row tail took
      // ~1 s: l3d bench, 23 Nov). HY_MID_DEC=0: by the step's rows alone.
      ops::qmvm_cfg.cap = moe_op.m1_cap = (mid_dec && mn > 8) ? 8 : 1 << 30;
      ops::qmvm_cfg.plain = mid_dec && mn > 8;  // and its <= 8-row linear calls keep the pre-L3d launch shape
    }
    const BufRef& inv = y.sparse ? inv_sparse : inv_swa;
    {
      if (engram[li]) {
        const BufRef& eb = ebl[li];
        ops::mm(g, e, eb, y.e_v.q, ev, R);
        for (int s = 0; s < 4; s++) ops::mm(g, e, eb, y.e_k[s].q, ek.at((size_t)s * R * D * 2), R);
        HyEngram ea{R, D, 0, 0, FLT_EPSILON};
        e.k("hy_engram_mix").buf(0, ev).buf(1, y.e_vb).buf(2, ek).buf(3, y.e_kb).buf(4, y.e_gamma).buf(5, y.e_sc)
            .buf(6, y.e_nk).buf(7, y.e_nq).buf(8, X).buf(9, st.mask).args(10, ea);
        e.groups(S3(R), S3(256));
      }
      if (fz) ihc.pre_norm(e, X, y.ahc, xn, post, R, y.in_norm, eps, pend_in ? &br : nullptr);
      else ihc.pre(e, X, y.ahc, xc, post, R), ops::rmsnorm(e, "fbb", xc, y.in_norm, xn, R, D, eps);
      lmqa.project(g, e, xn, y.at, R);
      lmqa.write(e, lc.lat, y.at, st, inv, Hl);
      ops::KeySet ks;
      if (y.sparse) {
        int maxn = 0;
        for (auto& w : work) maxn = std::max(maxn, w.n);
        idx.keys(g, e, xn, y.ix, lc.tk, lc.gk, st, inv, maxn);
        ks = idx.select(g, e, lmqa.qr, xn, y.ix, lc.gk, st, inv);
      } else {
        ks.mode = 1, ks.window = window;
      }
      lmqa.attend(g, e, lc.lat, y.at, st, ks, inv, Hl, br);
      if (fz) ihc.pre_norm(e, X, y.fhc, xn, post, R, y.post_norm, eps, &br);
      else ihc.post(e, X, br, post, R), ihc.pre(e, X, y.fhc, xc, post, R), ops::rmsnorm(e, "fbb", xc, y.post_norm, xn, R, D, eps);
      if (!y.moe) {
        ops::mm(g, e, xn, y.gate.q, mlp_g, R);
        ops::mm(g, e, xn, y.up.q, mlp_u, R);
        HyEw s{R, inter, 0, 0, 0.f};
        e.k("hy_swiglu").buf(0, mlp_g).buf(1, mlp_u).buf(2, mlp_a).args(3, s);
        e.threads(S3(inter, R), S3(256));
        ops::mm(g, e, mlp_a, y.down.q, mlp_d, R);
        ops::rmsnorm(e, "bbb", mlp_d, y.fc2_norm, br, R, D, eps);
        end_post();
      } else if (gpu_moe && moe_op.m1_ok(y.mo, R)) {
        moe_op.decode_m1(g, e, xn, y.mo, R, br);
        end_post();
      } else {
        moe_op.route(g, e, xn, y.mo, R);
        if (gpu_moe) {
          if (R <= ops::MoeOp::kGpuRows) moe_op.experts_gpu(g, e, y.mo, R, br);
          else moe_op.experts_sorted(g, e, y.mo, R, br);
          end_post();
        }
      }
    }
  }

  // Logits (f32, V) of row `row` of X: hc_head, final norm (f32), lm_head in fp32.
  std::vector<float> head(const BufRef& X, int row) {
    c.sync();
    if (!head_h.buf) head_h = c.scratch((size_t)D * 4), head_hn = c.scratch((size_t)D * 4), head_lg = c.scratch((size_t)V * 4);
    c.label = "head";
    c.run([&](Enc& e) { heads_enc(e, X.at((size_t)row * 4 * D * 4), 1); });
    std::vector<float> out(V);
    memcpy(out.data(), head_lg.ptr<float>(), (size_t)V * 4);
    return out;
  }
  // Logits of rows [0, n) of X into head_lg [n][V] (each row's bits as head(X, row)).
  void heads_enc(Enc& e, const BufRef& X, int n) {
    ihc.pre(e, X, head_hc, head_h, post, n, 4);
    ops::rmsnorm(e, "fbf", head_h, final_norm, head_hn, n, D, eps);
    HyEw a{1, D, V, 0, 0};
    e.k("hy_lmhead2").buf(0, head_hn).buf(1, lm_head.q.wq).buf(2, lm_head.q.s).buf(3, lm_head.q.b).buf(4, head_lg).args(5, a);
    e.groups(S3((V + 7) / 8, n), S3(256));
  }

  // ---- Resident mode: every layer loaded once; per-layer paged caches shared by all sequences (block ids global).
  std::vector<Layer> layers;
  std::vector<LayerCache> caches;
  int nl_res = 0;
  void load_all(int nl) {
    nl_res = nl;
    const double t0 = ops::OpCtx::wall();
    for (int i = 0; i < nl; i++) layers.push_back(load_layer(i));
    fprintf(stderr, "hy4: %d layers resident in %.1f s, %.1f GiB allocated\n", nl, ops::OpCtx::wall() - t0,
            g.dev.currentAllocatedSize / 1073741824.0);
  }
  void alloc_caches(int total_blocks) {
    for (int i = 0; i < nl_res; i++) caches.push_back(alloc_cache(total_blocks, sparse[i]));
  }
  // One step through every resident layer; X [R][4][D] f32 holds the step's rows (embedded here).
  // One command buffer per step (HY_HOST_MOE: one per layer): Engram rows of every layer looked up first, then embed,
  // every layer and, with nheads > 0, the logits of rows [0, nheads) (head_lg, read after the step's wait).
  void step(const std::vector<ops::SeqWork>& w, const BufRef& X, int nheads = 0) {
    c.sync(), st.fill(w, pad_id, image_id, video_id);
    if (host_moe()) {
      prefetch_engram(w);
      embed_rows(X);
      for (int i = 0; i < nl_res; i++) layer(i, layers[i], X, caches[i], w);
      if (nheads) { c.sync(); c.run([&](Enc& e) { heads_enc(e, X, nheads); }); }
      return;
    }
    std::vector<int> lis;
    for (int i = 0; i < nl_res; i++)
      if (engram[i]) lis.push_back(i);
    lookup_engram(lis, w);
    c.label = "step";
    c.run([&](Enc& e) {
      embed_enc(e, X);
      for (int i = 0; i < nl_res; i++) layer_enc(e, i, layers[i], X, caches[i], w, i > 0, i + 1 < nl_res);
      if (nheads) heads_enc(e, X, nheads);
    }, nheads == 0);
  }
  const float* logits(int row) const { return head_lg.ptr<float>() + (size_t)row * V; }

  // Layer-streaming forward (gates on a machine that cannot hold the model): each layer is loaded into one arena, run
  // over every sequence in chunks of `chunk` rows (exercising the paged caches and chunked prefill), then dropped.
  // HY4_LAYERS=n stops after n layers; HY4_DUMP=dir writes each sequence's streams [T][4][D] f32 after every layer
  // (HY4_DUMP_LAST=1: the last row only). Returns the last row's logits per sequence.
  int first_moe() const { for (int i = 0; i < L; i++) if (moe[i]) return i; return -1; }
  std::vector<std::vector<float>> forward_stream(const std::vector<std::vector<int>>& seqs, int chunk) {
    const int NS = (int)seqs.size();
    int T = 0;
    for (auto& s : seqs) T = std::max(T, (int)s.size());
    const int nb = (T + 31) / 32;
    reserve(chunk, 1, nb * 32);
    std::vector<int> blocks(nb);
    for (int b = 0; b < nb; b++) blocks[b] = b;
    std::vector<BufRef> Xs(NS);
    for (int s = 0; s < NS; s++) {
      Xs[s] = c.scratch((size_t)seqs[s].size() * 4 * D * 4);
      for (int p0 = 0; p0 < (int)seqs[s].size(); p0 += chunk) {
        const int n = std::min(chunk, (int)seqs[s].size() - p0);
        std::vector<ops::SeqWork> w{{0, p0, n, &seqs[s], &blocks}};
        c.sync(), st.fill(w, pad_id, image_id, video_id);
        embed_rows(Xs[s].at((size_t)p0 * 4 * D * 4));
      }
    }
    LayerCache cs = alloc_cache(nb, true);  // reused by every layer (one layer resident)
    static ops::Arena arena;
    if (!arena.b) { arena.cap = (size_t)3 << 30; arena.b = g.alloc(arena.cap); }
    const int nl = knob::i(KN::HY4_LAYERS, L);
    const char* dump = knob::raw(KN::HY4_DUMP);
    const bool dump_last = knob::on(KN::HY4_DUMP_LAST);
    for (int li = 0; li < nl; li++) {
      const double t0 = ops::OpCtx::wall();
      c.sync();  // the previous layer's last command buffer still reads the arena (and writes the dumped streams)
      arena.off = 0;
      c.arena = &arena;
      Layer y = load_layer(li);
      c.arena = nullptr;
      const double t1 = ops::OpCtx::wall();
      // HY4_TEACH=refdir: start every layer from the reference's input streams (its dump of layer li - 1,
      // ref_hy4.py HY4_DUMP .npy f32 [T][4][D]), so the dump after this layer measures this layer's error alone.
      if (const char* teach = knob::raw(KN::HY4_TEACH); teach && li > 0)
        for (int s = 0; s < NS; s++) {
          char fn[512];
          snprintf(fn, sizeof fn, "%s/l%02d_s%d.npy", teach, li - 1, s);
          FILE* f = fopen(fn, "rb");
          if (!f) { fprintf(stderr, "HY4_TEACH: no %s\n", fn); exit(1); }
          char hdr[10];
          fread(hdr, 1, 10, f);
          const int hl = (unsigned char)hdr[8] | ((unsigned char)hdr[9] << 8);  // npy v1 header length
          fseek(f, 10 + hl, SEEK_SET);
          const size_t n = seqs[s].size() * 4 * D;
          if (fread(Xs[s].ptr<float>(), 4, n, f) != n) { fprintf(stderr, "HY4_TEACH: short %s\n", fn); exit(1); }
          fclose(f);
        }
      for (int s = 0; s < NS; s++)
        for (int p0 = 0; p0 < (int)seqs[s].size(); p0 += chunk) {
          const int n = std::min(chunk, (int)seqs[s].size() - p0);
          std::vector<ops::SeqWork> w{{0, p0, n, &seqs[s], &blocks}};
          c.sync(), st.fill(w, pad_id, image_id, video_id);
          layer(li, y, Xs[s].at((size_t)p0 * 4 * D * 4), cs, w);
          // HY4_RLOG_POS=p (debug): after each MoE layer, the router logits [E] f32 and the picks [K] i32 + weights [K]
          // f32 of sequence 0's position p, appended to HY4_DUMP/rlog_p<p>.bin (one record per MoE layer, layer order).
          if (static const int rp = knob::i(KN::HY4_RLOG_POS, -1); rp >= 0 && s == 0 && y.moe && rp >= p0 && rp < p0 + n && dump) {
            c.sync();
            char fn[512];
            snprintf(fn, sizeof fn, "%s/rlog_p%d.bin", dump, rp);
            if (FILE* f = fopen(fn, li == first_moe() ? "wb" : "ab")) {
              const int r = rp - p0;
              fwrite(&li, 4, 1, f);
              fwrite(moe_op.rlog.ptr<float>() + (size_t)r * moe_op.sp.E, 4, moe_op.sp.E, f);
              fwrite(moe_op.ridx.ptr<int>() + (size_t)r * moe_op.sp.K, 4, moe_op.sp.K, f);
              fwrite(moe_op.rw.ptr<float>() + (size_t)r * moe_op.sp.K, 4, moe_op.sp.K, f);
              fclose(f);
            }
          }
        }
      fprintf(stderr, "layer %2d (%s%s%s) load %.1f s, run %.1f s\n", li, sparse[li] ? "sparse" : "swa", moe[li] ? ", moe" : "",
              engram_of[li] ? ", engram" : "", t1 - t0, ops::OpCtx::wall() - t1);
      c.sync();
      // HY4_DUMP_LAYER: one 0-based layer, or a comma list ("5,11,17"); unset = every layer
      static const std::string dl_s = knob::raw(KN::HY4_DUMP_LAYER) ? knob::raw(KN::HY4_DUMP_LAYER) : "";
      bool dump_this = dl_s.empty();
      for (const char* q = dl_s.c_str(); *q;) { dump_this |= atoi(q) == li; while (*q && *q != ',') q++; if (*q) q++; }
      if (dump && dump_this)
        for (int s = 0; s < NS; s++) {
          char fn[512];
          snprintf(fn, sizeof fn, "%s/eng_l%02d_s%d.bin", dump, li, s);
          const size_t T_ = seqs[s].size(), row = (size_t)4 * D * 4;
          if (FILE* f = fopen(fn, "wb")) {
            if (dump_last) fwrite(Xs[s].ptr<char>() + (T_ - 1) * row, 1, row, f);
            else fwrite(Xs[s].ptr<char>(), 1, T_ * row, f);
            fclose(f);
          }
        }
    }
    c.prof_dump("stream");
    std::vector<std::vector<float>> outs;
    for (int s = 0; s < NS; s++) outs.push_back(head(Xs[s], (int)seqs[s].size() - 1));
    return outs;
  }
};

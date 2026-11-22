// Qwen35::load_glm_mtp: GLM-5.3's MTP layer from its bf16 tensors, quantized at load (models/qwen35/glm_mtp_head.h).
#pragma once
#include <chrono>

// MLX affine 4-bit, group 64, of `rows` bf16 rows of length K (as load_qlinear_bf16_q8): w = s * q + b, q in [0, 15],
// low nibble first. W: rows * K / 2 bytes; S, Bz: rows * K / 64 bf16 values.
inline void glm_q4_rows(const uint16_t* src, size_t rows, int K, uint8_t* W, uint16_t* S, uint16_t* Bz) {
  dispatch_apply(rows, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
    const uint16_t* w = src + r * K;
    for (int g0 = 0; g0 < K; g0 += 64) {
      float lo = INFINITY, hi = -INFINITY;
      for (int i = 0; i < 64; i++) { const float v = bf16_to_f(w[g0 + i]); lo = std::min(lo, v); hi = std::max(hi, v); }
      float sc = (hi - lo) / 15.f;
      if (sc == 0) sc = 1e-8f;
      const uint16_t sb = f_to_bf16(sc), bb = f_to_bf16(lo);
      const float scr = bf16_to_f(sb), lor = bf16_to_f(bb);
      S[r * (K / 64) + g0 / 64] = sb;
      Bz[r * (K / 64) + g0 / 64] = bb;
      uint8_t* o = W + (r * K + g0) / 2;
      for (int i = 0; i < 64; i += 2) {
        const auto q = [&](int j) {
          return (uint8_t)std::min(15.f, std::max(0.f, std::round((bf16_to_f(w[g0 + j]) - lor) / scr)));
        };
        o[i / 2] = (uint8_t)(q(i) | (q(i + 1) << 4));
      }
    }
  });
}

// A 4-bit stack [E][N][K] for E matrices of N rows (MoeW's layout: wq, then scales, then biases, matrix-major).
inline MoeW glm_moe_alloc(Gpu& g, int E, int N, int K) {
  MoeW m;
  m.E = E, m.N = N, m.K = K, m.bits = 4;
  const size_t wq = (size_t)E * N * K / 2, sb = (size_t)E * N * (K / 64) * 2;
  id<MTLBuffer> buf = g.alloc(wq + 2 * sb);
  m.wq = BufRef(buf, 0), m.s = BufRef(buf, wq), m.b = BufRef(buf, wq + sb);
  return m;
}
// Rows [n0, n0 + n) of matrix e of a stack from bf16 rows.
inline void glm_moe_put(MoeW& m, int e, int n0, const uint16_t* src, int n) {
  const size_t r0 = (size_t)e * m.N + n0;
  glm_q4_rows(src, n, m.K, m.wq.ptr<uint8_t>() + r0 * m.K / 2, m.s.ptr<uint16_t>() + r0 * (m.K / 64),
              m.b.ptr<uint16_t>() + r0 * (m.K / 64));
}

inline void Qwen35::load_glm_mtp(const std::string& dir, int pool) {
  const auto t0 = std::chrono::steady_clock::now();
  Checkpoint ck(dir);
  const json::Value& c = ck.config;
  if (!c.has("num_nextn_predict_layers") || c["num_nextn_predict_layers"].i() < 1 || c["hidden_size"].i() != cfg.hidden ||
      c["num_hidden_layers"].i() != cfg.layers || c["n_routed_experts"].i() != cfg.experts ||
      c["moe_intermediate_size"].i() != cfg.moe_inter || c["num_attention_heads"].i() != cfg.hq) {
    fprintf(stderr, "GLM_MTP: %s/config.json does not describe this model's MTP layer\n", dir.c_str());
    exit(1);
  }
  const int H = cfg.hidden, NH = cfg.hq, QL = cfg.glm_qlora, I = cfg.moe_inter;
  const std::string p = "model.layers." + std::to_string(cfg.layers) + ".", a = p + "self_attn.", ix = a + "indexer.";
  auto q4 = [&](std::vector<std::string> n) {
    for (auto& s : n) s += ".weight";
    return load_qlinear_bf16_q8(g, ck, n, 4);
  };
  auto rows16 = [&](const std::string& n, size_t elems) {
    auto& ti = ck.info(n);
    if (ti.dtype != "BF16" || ti.nbytes != elems * 2) ck.reject(n, "expected " + std::to_string(elems) + " bf16 values");
    std::vector<uint16_t> v(elems);
    ck.read_into(ti, v.data(), v.size() * 2);
    return v;
  };
  auto h = std::make_unique<GlmMtpHead>();
  Layer& ly = h->ly;
  ly.linear = false;
  ly.hkv = 1, ly.dh = 256, ly.rot = cfg.rot, ly.theta = cfg.theta;
  ly.glm_full = true;  // the MTP layer has its own indexer
  ly.glm_dense = false;
  ly.idx = pool;
  ly.in_norm = ck.load(g, p + "input_layernorm.weight", H);
  ly.post_norm = ck.load(g, p + "post_attention_layernorm.weight", H);
  ly.in_proj = q4({a + "q_a_proj", a + "kv_a_proj_with_mqa", ix + "wk", ix + "weights_proj"});
  ly.qb = q4({a + "q_b_proj", ix + "wq_b"});
  ly.ikn_w = ck.load(g, ix + "k_norm.weight", 128);
  ly.ikn_b = ck.load(g, ix + "k_norm.bias", 128);
  ly.q_norm = ck.load(g, a + "q_a_layernorm.weight", QL);
  ly.k_norm = ck.load(g, a + "kv_a_layernorm.weight", 512);
  if (ly.in_proj.N != QL + 576 + 128 + 32 || ly.in_proj.K != H || ly.qb.N != NH * 256 + 32 * 128 || ly.qb.K != QL)
    ck.reject(a + "q_a_proj", "fused projection shapes");
  {  // kv_b [NH * (192 + 256), 512] -> embed_q[h] = k_nope^T [512, 192], unembed_out[h] = v [256, 512] (mlx-lm sanitize)
    const std::vector<uint16_t> kvb = rows16(a + "kv_b_proj.weight", (size_t)NH * 448 * 512);
    ly.embed_q = glm_moe_alloc(g, NH, 512, 192);
    ly.unembed_out = glm_moe_alloc(g, NH, 256, 512);
    std::vector<uint16_t> wk((size_t)512 * 192);
    for (int hh = 0; hh < NH; hh++) {
      const uint16_t* base = kvb.data() + (size_t)hh * 448 * 512;
      for (int d = 0; d < 192; d++)
        for (int l = 0; l < 512; l++) wk[(size_t)l * 192 + d] = base[(size_t)d * 512 + l];
      glm_moe_put(ly.embed_q, hh, 0, wk.data(), 512);
      glm_moe_put(ly.unembed_out, hh, 0, base + (size_t)192 * 512, 256);
    }
  }
  ly.out_proj = q4({a + "o_proj"});
  ly.proj = ly.in_proj.N;
  ly.gate_up = q4({p + "mlp.shared_experts.gate_proj", p + "mlp.shared_experts.up_proj"});
  ly.down = q4({p + "mlp.shared_experts.down_proj"});
  {
    std::vector<uint16_t> rows = rows16(p + "mlp.gate.weight", (size_t)cfg.experts * H);
    ly.router.E = 1, ly.router.K = H, ly.router.bits = 16, ly.router.N = cfg.experts;
    ly.router.wq = g.alloc(rows.size() * 2);
    memcpy(ly.router.wq.ptr<char>(), rows.data(), rows.size() * 2);
    ly.router.s = ly.router.b = ly.router.wq;
  }
  ck.need_dtype(p + "mlp.gate.e_score_correction_bias", "F32");
  ly.ebias = ck.load(g, p + "mlp.gate.e_score_correction_bias");
  ly.egu = glm_moe_alloc(g, cfg.experts, 2 * I, H);
  ly.edown = glm_moe_alloc(g, cfg.experts, H, I);
  for (int e = 0; e < cfg.experts; e++) {
    const std::string x = p + "mlp.experts." + std::to_string(e) + ".";
    glm_moe_put(ly.egu, e, 0, rows16(x + "gate_proj.weight", (size_t)I * H).data(), I);
    glm_moe_put(ly.egu, e, I, rows16(x + "up_proj.weight", (size_t)I * H).data(), I);
    glm_moe_put(ly.edown, e, 0, rows16(x + "down_proj.weight", (size_t)H * I).data(), H);
  }
  h->eh = q4({p + "eh_proj"});
  if (h->eh.N != H || h->eh.K != 2 * H) ck.reject(p + "eh_proj.weight", "expected [hidden, 2 x hidden]");
  h->enorm = ck.load(g, p + "enorm.weight", H);
  h->hnorm = ck.load(g, p + "hnorm.weight", H);
  h->snorm = ck.load(g, p + "shared_head.norm.weight", H);
  h->load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "GLM MTP layer loaded from %s (bf16 -> 4-bit g64 at load, %.1f s; KV pool %d)\n", dir.c_str(), h->load_s, pool);
  glm_mtp_head = std::move(h);
}

// Qwen3.6-35B-A3B (qwen3_5_moe) on the Spark engine: the 27B's GDN / gated attention (model.cu, same
// architecture family) with the Qwen MoE block (router softmax top-8 renormalised, sigmoid-gated shared expert; the
// Metal port's moe_route / moe_combine arithmetic) and the checkpoint's MTP head as drafter. the development notes is the study log.
#include "model.h"

#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstring>

#include "gemv.h"

extern int g_gemv4_mma_min;  // gemv.cu

using namespace q36;

static float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

namespace {
struct Loader {
  Checkpoint& T;
  size_t bytes = 0;
  const STensor& get(const std::string& k, const char* dt = nullptr) {
    auto& s = T.get(k);
    if (dt && s.dtype != dt) DIE("%s: expected %s, got %s", k.c_str(), dt, s.dtype.c_str());
    return s;
  }
  void* up(const STensor& s) {
    void* d = dalloc<uint8_t>(s.bytes);
    CK(cudaMemcpy(d, s.data, s.bytes, cudaMemcpyHostToDevice));
    T.release(s);
    bytes += s.bytes;
    return d;
  }
  bf16* bf(const std::string& k) { return (bf16*)up(get(k, "BF16")); }
  float scalar(const std::string& k) {
    auto& s = T.get(k);
    if (s.dtype == "F32") return *(const float*)s.data;
    if (s.dtype == "BF16") return bf2f(*(const uint16_t*)s.data);
    DIE("%s: scalar dtype %s", k.c_str(), s.dtype.c_str());
  }
  float* f32_from_bf16(const std::string& k, float (*fn)(float) = nullptr) {
    auto& s = get(k, "BF16");
    std::vector<float> v(s.numel());
    const uint16_t* p = (const uint16_t*)s.data;
    for (size_t i = 0; i < v.size(); i++) v[i] = fn ? fn(bf2f(p[i])) : bf2f(p[i]);
    float* d = dalloc<float>(v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
  }
  // bf16 matrices concatenated along rows, zero-padded to `rows` rows
  bf16* bfcat(const std::vector<std::string>& names, int rows) {
    int K = -1, r = 0;
    for (auto& n : names) {
      auto& s = get(n, "BF16");
      int k = (int)(s.numel() / s.shape[0]);
      if (K >= 0 && k != K) DIE("bfcat K mismatch %s", n.c_str());
      K = k;
    }
    bf16* d = dalloc<bf16>((size_t)rows * K);
    CK(cudaMemset(d, 0, (size_t)rows * K * 2));
    for (auto& n : names) {
      auto& s = get(n, "BF16");
      if (r + s.shape[0] > rows) DIE("bfcat overflow %s", n.c_str());
      CK(cudaMemcpy(d + (size_t)r * K, s.data, s.bytes, cudaMemcpyHostToDevice));
      r += (int)s.shape[0];
      bytes += s.bytes;
      T.release(s);
    }
    return d;
  }
  // FP8 per-channel linear(s), concatenated along N
  Fp8W lfp8(const std::vector<std::string>& names) {
    Fp8W w;
    int K = -1;
    for (auto& n : names) {
      auto& s = get(n + ".weight", "F8_E4M3");
      if (K >= 0 && K != s.shape[1]) DIE("K mismatch in concat %s", n.c_str());
      K = (int)s.shape[1];
      w.N += (int)s.shape[0];
    }
    w.K = K;
    w.q = dalloc<fp8>((size_t)w.N * K);
    w.scale = dalloc<float>(w.N);
    size_t row = 0;
    for (auto& n : names) {
      auto& s = get(n + ".weight");
      auto& sc = get(n + ".weight_scale", "BF16");
      CK(cudaMemcpy(w.q + row * K, s.data, s.bytes, cudaMemcpyHostToDevice));
      std::vector<float> f(s.shape[0]);
      for (size_t i = 0; i < f.size(); i++) f[i] = bf2f(((const uint16_t*)sc.data)[i]);
      CK(cudaMemcpy(w.scale + row, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
      row += s.shape[0];
      bytes += s.bytes;
      T.release(s);
    }
    return w;
  }
  Fp4W lfp4(const std::string& n) {
    Fp4W w;
    auto& q = get(n + ".weight_packed", "U8");
    auto& sc = get(n + ".weight_scale", "F8_E4M3");
    w.N = (int)q.shape[0];
    w.K = (int)q.shape[1] * 2;
    std::vector<uint8_t> sw(sf_bytes(w.N, w.K), 0);
    const uint8_t* src = sc.data;
    int nkb = w.K / 16;
    for (int r = 0; r < w.N; r++)
      for (int kb = 0; kb < nkb; kb++) sw[sf_offset_host(r, kb, w.K)] = src[(size_t)r * nkb + kb];
    w.q = (uint8_t*)up(q);
    w.sf = dalloc<uint8_t>(sw.size());
    CK(cudaMemcpy(w.sf, sw.data(), sw.size(), cudaMemcpyHostToDevice));
    bytes += sw.size();
    w.alpha_w = 1.f / scalar(n + ".weight_global_scale");
    w.gin = scalar(n + ".input_global_scale");
    return w;
  }
  // bf16 linears (rows concatenated) quantized to FP8 per channel on the GPU (MTP head)
  Fp8W w8(const std::vector<std::string>& names) {
    int N = 0, K = -1;
    std::vector<std::string> ws;
    for (auto& n : names) {
      auto& s = get(n + ".weight", "BF16");
      K = (int)s.shape[1];
      N += (int)s.shape[0];
      ws.push_back(n + ".weight");
    }
    bf16* tmp = bfcat(ws, N);
    Fp8W w;
    w.N = N, w.K = K;
    w.q = dalloc<fp8>((size_t)N * K);
    w.scale = dalloc<float>(N);
    q36k::w8_quant(tmp, N, K, w.q, w.scale, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(tmp));
    return w;
  }

  // Routed experts of one layer: gate / up rows interleaved, per-row scales, stacked per expert.
  void experts(const std::string& p, Q36Experts& x, bool fast) {
    const int N13 = 2 * MI, K13 = HID, N2 = HID, K2 = MI;
    const std::string e0 = p + "experts.0.";
    x.fp4 = T.has(e0 + "gate_proj.weight_packed");
    std::vector<float> rs13((size_t)NE * N13), rs2((size_t)NE * N2), gin13(NE), gin2(NE), al13(NE), al2(NE);
    if (x.fp4) {
      x.w13_st = (size_t)N13 * K13 / 2, x.s13_st = (size_t)N13 * K13 / 16;
      x.w2_st = (size_t)N2 * K2 / 2, x.s2_st = (size_t)N2 * K2 / 16;
    } else {
      x.w13_st = (size_t)N13 * K13, x.w2_st = (size_t)N2 * K2;
    }
    std::vector<uint8_t> w13(NE * x.w13_st), w2(NE * x.w2_st), s13(NE * x.s13_st), s2(NE * x.s2_st);
    bool same_gin = true;
    for (int e = 0; e < NE; e++) {
      const std::string q = p + "experts." + std::to_string(e) + ".";
      const std::string g = q + "gate_proj", u = q + "up_proj", d = q + "down_proj";
      if (x.fp4) {
        auto& gw = get(g + ".weight_packed", "U8");
        auto& uw = get(u + ".weight_packed", "U8");
        auto& dw = get(d + ".weight_packed", "U8");
        auto& gs = get(g + ".weight_scale", "F8_E4M3");
        auto& us = get(u + ".weight_scale", "F8_E4M3");
        auto& ds = get(d + ".weight_scale", "F8_E4M3");
        if (gw.shape[0] != MI || gw.shape[1] != K13 / 2 || dw.shape[0] != N2 || dw.shape[1] != K2 / 2) DIE("%s shapes", q.c_str());
        const size_t wr = K13 / 2, sr = K13 / 16;
        for (int i = 0; i < MI; i++) {
          memcpy(&w13[e * x.w13_st + (2 * i) * wr], gw.data + i * wr, wr);
          memcpy(&w13[e * x.w13_st + (2 * i + 1) * wr], uw.data + i * wr, wr);
          memcpy(&s13[e * x.s13_st + (2 * i) * sr], gs.data + i * sr, sr);
          memcpy(&s13[e * x.s13_st + (2 * i + 1) * sr], us.data + i * sr, sr);
        }
        memcpy(&w2[e * x.w2_st], dw.data, x.w2_st);
        memcpy(&s2[e * x.s2_st], ds.data, x.s2_st);
        const float gg = scalar(g + ".weight_global_scale"), ug = scalar(u + ".weight_global_scale");
        const float dg = scalar(d + ".weight_global_scale");
        for (int i = 0; i < MI; i++) rs13[(size_t)e * N13 + 2 * i] = 1.f / gg, rs13[(size_t)e * N13 + 2 * i + 1] = 1.f / ug;
        for (int i = 0; i < N2; i++) rs2[(size_t)e * N2 + i] = 1.f / dg;
        gin13[e] = scalar(g + ".input_global_scale");
        gin2[e] = scalar(d + ".input_global_scale");
        same_gin &= gg == ug && gin13[e] == scalar(u + ".input_global_scale");
        al13[e] = 1.f / (gg * gin13[e]);
        al2[e] = 1.f / (dg * gin2[e]);
        for (auto* s : {&gw, &uw, &dw, &gs, &us, &ds}) T.release(*s);
      } else {
        auto& gw = get(g + ".weight", "F8_E4M3");
        auto& uw = get(u + ".weight", "F8_E4M3");
        auto& dw = get(d + ".weight", "F8_E4M3");
        auto& gs = get(g + ".weight_scale", "BF16");
        auto& us = get(u + ".weight_scale", "BF16");
        auto& ds = get(d + ".weight_scale", "BF16");
        if (gw.shape[0] != MI || gw.shape[1] != K13 || dw.shape[0] != N2 || dw.shape[1] != K2) DIE("%s shapes", q.c_str());
        for (int i = 0; i < MI; i++) {
          memcpy(&w13[e * x.w13_st + (size_t)(2 * i) * K13], gw.data + (size_t)i * K13, K13);
          memcpy(&w13[e * x.w13_st + (size_t)(2 * i + 1) * K13], uw.data + (size_t)i * K13, K13);
          rs13[(size_t)e * N13 + 2 * i] = bf2f(((const uint16_t*)gs.data)[i]);
          rs13[(size_t)e * N13 + 2 * i + 1] = bf2f(((const uint16_t*)us.data)[i]);
        }
        memcpy(&w2[e * x.w2_st], dw.data, x.w2_st);
        for (int i = 0; i < N2; i++) rs2[(size_t)e * N2 + i] = bf2f(((const uint16_t*)ds.data)[i]);
        for (auto* s : {&gw, &uw, &dw, &gs, &us, &ds}) T.release(*s);
      }
    }
    auto upv = [&](const void* src, size_t n) {
      uint8_t* d = dalloc<uint8_t>(n);
      CK(cudaMemcpy(d, src, n, cudaMemcpyHostToDevice));
      bytes += n;
      return d;
    };
    x.w13 = upv(w13.data(), w13.size());
    x.w2 = upv(w2.data(), w2.size());
    x.rs13 = (float*)upv(rs13.data(), rs13.size() * 4);
    x.rs2 = (float*)upv(rs2.data(), rs2.size() * 4);
    if (!x.fp4) return;
    x.s13 = upv(s13.data(), s13.size());
    x.s2 = upv(s2.data(), s2.size());
    if (!fast) return;
    if (!same_gin) DIE("%s: gate / up global scales differ (the fast grouped GEMM needs one alpha per expert)", p.c_str());
    x.sf13_st = sf_bytes(N13, K13), x.sf2_st = sf_bytes(N2, K2);
    x.sf13 = dalloc<uint8_t>(NE * x.sf13_st);
    x.sf2 = dalloc<uint8_t>(NE * x.sf2_st);
    CK(cudaMemset(x.sf13, 0, NE * x.sf13_st));
    CK(cudaMemset(x.sf2, 0, NE * x.sf2_st));
    for (int e = 0; e < NE; e++) {
      q36k::sf_reorder(x.s13 + e * x.s13_st, N13, K13, x.sf13 + e * x.sf13_st, 0);
      q36k::sf_reorder(x.s2 + e * x.s2_st, N2, K2, x.sf2 + e * x.sf2_st, 0);
    }
    CK(cudaDeviceSynchronize());
    x.al13 = (float*)upv(al13.data(), NE * 4);
    x.al2 = (float*)upv(al2.data(), NE * 4);
    x.gin13 = (float*)upv(gin13.data(), NE * 4);
    x.gin2 = (float*)upv(gin2.data(), NE * 4);
    bytes += NE * (x.sf13_st + x.sf2_st);
  }
};

std::vector<std::string> list_shards(const std::string& dir) {
  std::vector<std::string> out;
  DIR* dp = opendir(dir.c_str());
  if (!dp) DIE("open %s", dir.c_str());
  while (auto* e = readdir(dp)) {
    std::string n = e->d_name;
    if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") out.push_back(dir + "/" + n);
  }
  closedir(dp);
  std::sort(out.begin(), out.end());
  return out;
}
}  // namespace

static Loader* g_ld = nullptr;  // load() -> load_mtp()

void Model::load(const std::string& dir, int max_rows_, int max_logits_, int max_slots_, size_t kv_bytes, int n_snap_) {
  n_snap = n_snap_;
  auto t0 = std::chrono::steady_clock::now();
  max_rows = max_rows_;
  max_logits = max_logits_;
  max_slots = max_slots_;
  st = 0;  // load on the legacy stream (ordered with the loader's cudaMemcpy / cudaMemset)
  if (Checkpoint::convert_on() && fmt::VCkpt::wants(dir)) {  // CONVERT=1 (preview): GGUF (qwen35moe), HF block FP8 / bf16
    T.open_virtual(dir);
    if (env_int("KV8", 0) && T.kv_scales_default() && !env_int("KV8_UNCALIBRATED", 0))
      DIE("KV8=1 needs calibrated k_scale / v_scale, which %s does not carry: set KV_SCALES=<a checkpoint dir with them, "
          "e.g. unsloth/Qwen3.6-35B-A3B-NVFP4>, or KV8=0 (KV8_UNCALIBRATED=1 runs with 1.0)", dir.c_str());
  } else {
    shards = list_shards(dir);
    for (auto& f : shards) T.open_file(f);
  }
  Loader ld{T};
  q36k::init();
  const bool fast = !g_exact;
  const std::string P = "model.language_model.";
  embed = ld.bf(P + "embed_tokens.weight");
  fnorm = ld.bf(P + "norm.weight");
  lm_head = ld.lfp8({"lm_head"});
  L.resize(n_layers);
  for (int i = 0; i < n_layers; i++) {
    Q36Layer& l = L[i];
    std::string p = P + "layers." + std::to_string(i) + ".";
    l.gdn = (i % 4) != 3;
    l.ln1 = ld.bf(p + "input_layernorm.weight");
    l.ln2 = ld.bf(p + "post_attention_layernorm.weight");
    if (l.gdn) {
      std::string a = p + "linear_attn.";
      l.qkvz = ld.lfp8({a + "in_proj_qkv", a + "in_proj_z"});
      l.out = ld.lfp8({a + "out_proj"});
      if (l.qkvz.N != GDN_CONV + GDN_Z || l.out.K != GDN_Z) DIE("layer %d: GDN shapes", i);
      l.ab = ld.bfcat({a + "in_proj_b.weight", a + "in_proj_a.weight"}, 2 * GDN_VH);
      l.convw = ld.bf(a + "conv1d.weight");
      l.negA = ld.f32_from_bf16(a + "A_log", [](float x) { return -expf(x); });
      l.dtb = ld.f32_from_bf16(a + "dt_bias");
      l.gnorm = ld.bf(a + "norm.weight");
      n_gdn++;
    } else {
      std::string a = p + "self_attn.";
      l.qkv = ld.lfp8({a + "q_proj", a + "k_proj", a + "v_proj"});
      l.o = ld.lfp8({a + "o_proj"});
      if (l.qkv.N != ATT_RW) DIE("layer %d: qkv N %d != %d", i, l.qkv.N, ATT_RW);
      l.qn = ld.bf(a + "q_norm.weight");
      l.kn = ld.bf(a + "k_norm.weight");
      l.kscale = ld.scalar(a + "k_scale");
      l.vscale = ld.scalar(a + "v_scale");
      n_att++;
    }
    std::string m = p + "mlp.";
    l.router = ld.bfcat({m + "gate.weight", m + "shared_expert_gate.weight"}, RN);
    std::string s = m + "shared_expert.";
    if (T.has(s + "gate_proj.weight_packed")) {
      l.sg.fp4 = l.su.fp4 = l.sd.fp4 = true;
      l.sg.f4 = ld.lfp4(s + "gate_proj");
      l.su.f4 = ld.lfp4(s + "up_proj");
      l.sd.f4 = ld.lfp4(s + "down_proj");
      gemv_prepare_fp4(l.sg.f4), gemv_prepare_fp4(l.su.f4), gemv_prepare_fp4(l.sd.f4);
    } else {
      l.sg.f8 = ld.lfp8({s + "gate_proj", s + "up_proj"});
      l.sd.f8 = ld.lfp8({s + "down_proj"});
    }
    ld.experts(m, l.ex, fast);
    if (i == 0 || i == n_layers - 1)
      fprintf(stderr, "layer %d: %s, experts %s, shared %s\n", i, l.gdn ? "GDN" : "attention", l.ex.fp4 ? "nvfp4" : "fp8",
              l.sg.fp4 ? "nvfp4" : "fp8");
  }
  has_mtp = env_int("MTP", 1) && T.has("mtp.fc.weight");
  if (has_mtp) {
    g_ld = &ld;
    load_mtp();
    g_ld = nullptr;
  }
  CK(cudaDeviceSynchronize());
  T.done();
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  for (auto& f : shards) {  // unified memory: don't hold the weights twice
    int fd = ::open(f.c_str(), O_RDONLY);
    if (fd >= 0) {
      posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      ::close(fd);
    }
  }
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "loaded %.2f GB of weights in %.1f s (%d attention, %d GDN layers, MTP %s)\n", ld.bytes / 1e9, secs,
          n_att, n_gdn, has_mtp ? "on" : "off");

  // ---- caches
  kv8 = env_int("KV8", 0);
  const int nkv = n_att + (has_mtp ? 1 : 0);
  size_t page_bytes = 0;
  for (int i = 0; i < nkv; i++) page_bytes += (size_t)2 * ATT_KVH * PAGE * ATT_D * kv_esz_at(i);
  n_pages = (int)(kv_bytes / page_bytes);
  max_pages = cdiv(262144, PAGE);
  for (int i = 0; i < nkv; i++) {
    kc.push_back(dalloc<uint8_t>((size_t)n_pages * ATT_KVH * PAGE * ATT_D * kv_esz_at(i)));
    vc.push_back(dalloc<uint8_t>((size_t)n_pages * ATT_KVH * PAGE * ATT_D * kv_esz_at(i)));
  }
  {
    const char* e = getenv("STATE");
    std::string sv = e ? e : "fp32";
    state_dtype = sv == "bf16" ? 1 : sv == "fp16" ? 2 : 0;
  }
  const int nslot = max_slots + n_snap;
  for (int i = 0; i < n_gdn; i++) {
    gstate.push_back(dalloc<uint8_t>((size_t)nslot * GDN_VH * GDN_DK * GDN_DV * state_esz()));
    cstate.push_back(dalloc<bf16>((size_t)nslot * 3 * GDN_CONV));
    pconv.push_back(dalloc<bf16>((size_t)max_slots * MAXP * GDN_CONV));
    pend.push_back(dalloc<float>((size_t)max_slots * MAXP * GDN_VH * PEND_W));
  }
  block_table = dalloc<int>((size_t)max_slots * max_pages);
  h_block_table.assign((size_t)max_slots * max_pages, 0);
  CK(cudaMemset(block_table, 0, (size_t)max_slots * max_pages * 4));
  fprintf(stderr, "KV pool (%s): %d pages x %d tokens = %d tokens (%.1f GiB); GDN state %.1f GiB for %d slots\n",
          kv8 ? "fp8" : "bf16", n_pages, PAGE, n_pages * PAGE, (double)n_pages * page_bytes / (1 << 30),
          (double)n_gdn * nslot * (GDN_VH * GDN_DK * GDN_DV * state_esz() + 3 * GDN_CONV * 2) / (1 << 30), nslot);

  // ---- step buffers
  const int R = max_rows, Rp = (int)align_up(R, 128), RK = R * TOPK;
  d_tok = dalloc<int>(R);
  d_rowseq = dalloc<int>(R);
  d_rowpos = dalloc<int>(R);
  d_rope3 = dalloc<int>(3 * (size_t)R);
  d_seqslot = dalloc<int>(R);
  d_seqrow0 = dalloc<int>(R + 1);
  d_seqctx0 = dalloc<int>(R);
  d_lrows = dalloc<int>(max_logits);
  d_seqspec = dalloc<int>(R);
  d_seqnpend = dalloc<int>(R);
  d_seqchunk = dalloc<int>(R);
  for (int i = 0; i < NSTAGE; i++) {
    CK(cudaMallocHost(&h_pinned[i], sizeof(int) * (13 * R + 1 + max_logits)));
    CK(cudaMallocHost(&h_bt_pinned[i], sizeof(int) * (size_t)max_slots * max_pages));
    CK(cudaEventCreateWithFlags(&stage_ev[i], cudaEventDisableTiming));
  }
  const int bigN = std::max({GDN_CONV + GDN_Z, ATT_RW, 2 * INTER});
  x = dalloc<bf16>((size_t)R * HID);
  h = dalloc<bf16>((size_t)R * HID);
  hfin = dalloc<bf16>((size_t)R * HID);
  big = dalloc<bf16>((size_t)R * bigN);
  big2 = dalloc<bf16>((size_t)R * 2 * INTER);
  conv_out = dalloc<bf16>((size_t)R * GDN_CONV);
  abuf = dalloc<bf16>((size_t)R * 2 * GDN_VH);
  chist = dalloc<bf16>((size_t)R * 3 * GDN_CONV);
  mix = dalloc<bf16>((size_t)R * std::max(GDN_Z, ATT_QH * ATT_D));
  qbuf = dalloc<bf16>((size_t)R * ATT_QH * ATT_D);
  xl = dalloc<bf16>((size_t)std::max(max_logits, R) * HID);
  const int KQ = 2 * HID > GDN_Z ? 2 * HID : GDN_Z;  // widest fp8-quantized activation (MTP fc input / out_proj)
  a8.q = dalloc<fp8>((size_t)R * KQ);
  a8.scale = dalloc<float>(R);
  a8b.q = dalloc<fp8>((size_t)R * KQ);
  a8b.scale = dalloc<float>(R);
  a4.q = dalloc<uint8_t>((size_t)Rp * HID / 2);
  a4.sf = dalloc<uint8_t>(sf_bytes(Rp, HID));
  // MoE scratch
  rlog = dalloc<bf16>((size_t)R * RN);
  gu = dalloc<bf16>((size_t)RK * 2 * MI);
  hh = dalloc<bf16>((size_t)RK * MI);
  ye = dalloc<bf16>((size_t)RK * HID);
  shx = dalloc<bf16>((size_t)R * HID);
  m_idx = dalloc<int>(RK);
  m_wt = dalloc<float>(RK);
  m_sg = dalloc<float>(R);
  m_offs = dalloc<int>(NE + 1);
  m_perm = dalloc<int>(RK);
  m_inv = dalloc<int>(RK);
  m_tiles = dalloc<int>(3 * ((size_t)RK + NE));
  m_ntiles = dalloc<int>(1);
  m_cnt = dalloc<int>(NE);
  m_sfo13 = dalloc<long long>(NE);
  m_sfo2 = dalloc<long long>(NE);
  m_aq = dalloc<uint8_t>((size_t)RK * HID / 2);
  m_sfa = dalloc<uint8_t>(sf_bytes(RK + 128 * NE, HID));
  logits = dalloc<bf16>((size_t)std::max(max_logits, R) * VOCAB);
  d_argmax = dalloc<int>(std::max(max_logits, R));
  gemm_init(256 << 20);
  gemv_init(64 << 20);
  // exact: the NVFP4 GEMV's tensor-core variant (M >= 3 rows) sums in another order than the 1-2 row kernel, so a
  // verify block's rows would differ from plain decode's; keep every decode-sized step on the row kernel (drafted ==
  // plain bytes; the development notes). GEMV4_MMA_MIN overrides.
  if (g_exact_mode == 1 && !getenv("GEMV4_MMA_MIN")) g_gemv4_mma_min = GEMV_MAX + 1;
  attn.init(1 << 16, 1 << 13);
  if (env_int("Q36_GRAPH", 0)) attn.pad_to = env_int("Q36_GRAPH_PAD", 32);  // stable launch shapes
  gchunk.init(R, std::max(max_slots, 64));
  CK(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, 0));
  if (has_mtp) {
    mtp_prev = dalloc<bf16>((size_t)nslot * HID);
    CK(cudaMemset(mtp_prev, 0, (size_t)nslot * HID * 2));
    mtp_hin = dalloc<bf16>((size_t)R * HID);
    mtp_cat = dalloc<bf16>((size_t)R * 2 * HID);
    mtp_e = dalloc<bf16>((size_t)R * HID);
    mtp_x = dalloc<bf16>((size_t)R * HID);
    mtp_h = dalloc<bf16>((size_t)R * HID);
    md_tok = dalloc<int>(R);
    md_rowseq = dalloc<int>(R);
    md_rowpos = dalloc<int>(R);
    md_seqslot = dalloc<int>(R);
    md_seqrow0 = dalloc<int>(R + 1);
    md_seqctx0 = dalloc<int>(R);
    md_src = dalloc<int>(R);
    md_pslot = dalloc<int>(R);
    md_prow = dalloc<int>(R);
    md_am = dalloc<int>(R);
    md_zero = dalloc<int>(R);
    CK(cudaMemset(md_zero, 0, (size_t)R * 4));
    for (int i = 0; i < NSTAGE; i++) {
      CK(cudaMallocHost(&mh_pinned[i], sizeof(int) * (8 * R + 8)));
      CK(cudaEventCreateWithFlags(&mstage_ev[i], cudaEventDisableTiming));
    }
    mattn.init(1 << 16, 1 << 13);
    mattn.pad_to = attn.pad_to;
  }
  CK(cudaDeviceSynchronize());
  fprintf(stderr, "device memory allocated: %.1f GiB (preset %s)\n", DevMem::total() / double(1 << 30),
          g_exact_mode == 1 ? "exact: bf16 activations"
          : g_exact_mode == 2 ? "mixed: bf16 activations up to 8 rows, activation quant in prefill"
                              : "fast: checkpoint activation quant (W4A4 NVFP4 experts, W8A8 FP8 linears)");
}

void Model::load_mtp() {
  Loader& ld = *g_ld;
  const std::string p = "mtp.", a = "mtp.layers.0.self_attn.", m = "mtp.layers.0.mlp.";
  mtp.fc = ld.w8({p + "fc"});
  if (mtp.fc.K != 2 * HID || mtp.fc.N != HID) DIE("mtp.fc shape");
  mtp.ne = ld.bf(p + "pre_fc_norm_embedding.weight");
  mtp.nh = ld.bf(p + "pre_fc_norm_hidden.weight");
  mtp.norm = ld.bf(p + "norm.weight");
  Q36Layer& l = mtp.l;
  l.gdn = false;
  l.ln1 = ld.bf("mtp.layers.0.input_layernorm.weight");
  l.ln2 = ld.bf("mtp.layers.0.post_attention_layernorm.weight");
  l.qkv = ld.w8({a + "q_proj", a + "k_proj", a + "v_proj"});
  l.o = ld.w8({a + "o_proj"});
  if (l.qkv.N != ATT_RW) DIE("mtp qkv N %d", l.qkv.N);
  l.qn = ld.bf(a + "q_norm.weight");
  l.kn = ld.bf(a + "k_norm.weight");
  l.router = ld.bfcat({m + "gate.weight", m + "shared_expert_gate.weight"}, RN);
  l.sg.f8 = ld.w8({m + "shared_expert.gate_proj", m + "shared_expert.up_proj"});
  l.sd.f8 = ld.w8({m + "shared_expert.down_proj"});
  // routed experts: fused bf16 gate_up [E][2I][H] (gate rows first) -> interleaved rows, FP8 per row; down [E][H][I]
  Q36Experts& x = l.ex;
  x.fp4 = false;
  x.w13_st = (size_t)2 * MI * HID, x.w2_st = (size_t)HID * MI;
  {
    auto& gus = ld.get(m + "experts.gate_up_proj", "BF16");
    if (gus.shape.size() != 3 || gus.shape[0] != NE || gus.shape[1] != 2 * MI || gus.shape[2] != HID) DIE("mtp gate_up_proj shape");
    std::vector<uint16_t> il((size_t)NE * 2 * MI * HID);
    const uint16_t* src = (const uint16_t*)gus.data;
    for (int e = 0; e < NE; e++)
      for (int i = 0; i < MI; i++) {
        memcpy(&il[((size_t)e * 2 * MI + 2 * i) * HID], src + ((size_t)e * 2 * MI + i) * HID, HID * 2);
        memcpy(&il[((size_t)e * 2 * MI + 2 * i + 1) * HID], src + ((size_t)e * 2 * MI + MI + i) * HID, HID * 2);
      }
    ld.T.release(gus);
    bf16* tmp = dalloc<bf16>(il.size());
    CK(cudaMemcpy(tmp, il.data(), il.size() * 2, cudaMemcpyHostToDevice));
    x.w13 = (uint8_t*)dalloc<fp8>(il.size());
    x.rs13 = dalloc<float>((size_t)NE * 2 * MI);
    q36k::w8_quant(tmp, NE * 2 * MI, HID, (fp8*)x.w13, x.rs13, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(tmp));
  }
  {
    auto& dns = ld.get(m + "experts.down_proj", "BF16");
    if (dns.shape.size() != 3 || dns.shape[0] != NE || dns.shape[1] != HID || dns.shape[2] != MI) DIE("mtp down_proj shape");
    bf16* tmp = (bf16*)ld.up(dns);
    x.w2 = (uint8_t*)dalloc<fp8>((size_t)NE * HID * MI);
    x.rs2 = dalloc<float>((size_t)NE * HID);
    q36k::w8_quant(tmp, NE * HID, MI, (fp8*)x.w2, x.rs2, 0);
    CK(cudaDeviceSynchronize());
    CK(cudaFree(tmp));
  }
  mtp.lm = lm_head;
  mtp.lm.N = std::min(std::max(env_int("MTP_VOCAB", 98304), 1024) / 64 * 64, lm_head.N);
  fprintf(stderr, "MTP head loaded (bf16 -> FP8 per channel; draft vocabulary %d)\n", mtp.lm.N);
}

void Model::copy_slot(int src, int dst) {
  size_t sb = (size_t)GDN_VH * GDN_DK * GDN_DV * state_esz(), cb = (size_t)3 * GDN_CONV * 2;
  for (auto p : gstate) CK(cudaMemcpyAsync((uint8_t*)p + dst * sb, (uint8_t*)p + src * sb, sb, cudaMemcpyDeviceToDevice, st));
  for (auto p : cstate) CK(cudaMemcpyAsync((uint8_t*)p + dst * cb, (uint8_t*)p + src * cb, cb, cudaMemcpyDeviceToDevice, st));
  if (has_mtp)
    CK(cudaMemcpyAsync(mtp_prev + (size_t)dst * HID, mtp_prev + (size_t)src * HID, HID * 2, cudaMemcpyDeviceToDevice, st));
}

void Model::copy_page(int src, int dst) {
  for (size_t i = 0; i < kc.size(); i++) {
    size_t pb = (size_t)ATT_KVH * PAGE * ATT_D * kv_esz_at((int)i);
    CK(cudaMemcpyAsync((uint8_t*)kc[i] + dst * pb, (uint8_t*)kc[i] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync((uint8_t*)vc[i] + dst * pb, (uint8_t*)vc[i] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
  }
}

void Model::reset_slot(int slot) {
  size_t sb = (size_t)GDN_VH * GDN_DK * GDN_DV * state_esz();
  for (auto p : gstate) CK(cudaMemsetAsync((uint8_t*)p + (size_t)slot * sb, 0, sb, st));
  for (auto p : cstate) CK(cudaMemsetAsync(p + (size_t)slot * 3 * GDN_CONV, 0, 3 * GDN_CONV * 2, st));
}

// ------------------------------------------------------------------------------------------------ layers
void Model::gdn_layer(Q36Layer& l, int M, int ig) {
  k_rmsnorm_fp8(x, l.ln1, M, h, a8.q, a8.scale, st);
  if (exact_rows(M)) linx8(h, l.qkvz, big, nullptr, M, st);
  else lin8(a8, l.qkvz, big, nullptr, M, st);  // [M, 12288] = qkv | z
  if (M > 32) gemm_bf16(h, l.ab, abuf, M, 2 * GDN_VH, HID, st);
  else k_gemv_bf16(h, l.ab, M, 2 * GDN_VH, HID, abuf, st);
  k_gdn_conv(sd, big, l.qkvz.N, l.convw, cstate[ig], pconv[ig], chist, conv_out, st);
  k_gdn_recur(sd, conv_out, abuf, big + GDN_CONV, l.qkvz.N, l.negA, l.dtb, l.gnorm, gstate[ig], state_dtype, pend[ig],
              mix, st);
  gchunk.run(sd, conv_out, abuf, big + GDN_CONV, l.qkvz.N, l.negA, l.dtb, l.gnorm, gstate[ig], state_dtype, mix, st);
  if (exact_rows(M)) {
    linx8(mix, l.out, x, x, M, st);
  } else {
    k_quant_fp8(mix, M, GDN_Z, a8b.q, a8b.scale, st);
    lin8(a8b, l.out, x, x, M, st);
  }
}

void Model::attn_layer(Q36Layer& l, bf16* xr, int M, const StepDev& s, Attention& at, int kvi) {
  const bool f8 = kv8_at(kvi);
  k_rmsnorm_fp8(xr, l.ln1, M, h, a8.q, a8.scale, st);
  if (exact_rows(M)) linx8(h, l.qkv, big, nullptr, M, st);
  else lin8(a8, l.qkv, big, nullptr, M, st);
  k_attn_prep(s, big, l.qn, l.kn, qbuf, kc[kvi], vc[kvi], f8, l.kscale, l.vscale, st);
  at.run(s, qbuf, big, kc[kvi], vc[kvi], mix, f8, l.kscale, l.vscale, st);
  if (exact_rows(M)) {
    linx8(mix, l.o, xr, xr, M, st);
  } else {
    k_quant_fp8(mix, M, ATT_QH * ATT_D, a8b.q, a8b.scale, st);
    lin8(a8b, l.o, xr, xr, M, st);
  }
}

// shared expert of h (a8 holds h's fp8 rows) -> out [M][HID] (no residual)
void Model::shared_expert(Q36Layer& l, int M, bf16* out) {
  if (exact_rows(M)) {
    if (l.sg.fp4) {
      linx4(h, l.sg.f4, big, nullptr, M, st);
      linx4(h, l.su.f4, big2, nullptr, M, st);
      k_silu_mul_bf16(big, big2, INTER, M, INTER, big, st);
      linx4(big, l.sd.f4, out, nullptr, M, st);
    } else {
      linx8(h, l.sg.f8, big, nullptr, M, st);  // gate | up
      k_silu_mul_bf16(big, big + INTER, 2 * INTER, M, INTER, big2, st);
      linx8(big2, l.sd.f8, out, nullptr, M, st);
    }
  } else if (l.sg.fp4) {
    q36k::quant_fp4(h, M, HID, l.sg.f4.gin, a4.q, a4.sf, st);
    a4.gin = l.sg.f4.gin;
    lin4(a4, l.sg.f4, big, nullptr, M, st);
    if (l.su.f4.gin != l.sg.f4.gin) {
      q36k::quant_fp4(h, M, HID, l.su.f4.gin, a4.q, a4.sf, st);
      a4.gin = l.su.f4.gin;
    }
    lin4(a4, l.su.f4, big2, nullptr, M, st);
    k_silu_mul_fp4(big, big2, INTER, M, l.sd.f4.gin, a4.q, a4.sf, st);
    a4.gin = l.sd.f4.gin;
    lin4(a4, l.sd.f4, out, nullptr, M, st);
  } else {
    lin8(a8, l.sg.f8, big, nullptr, M, st);
    k_silu_mul_fp8(big, big + INTER, 2 * INTER, M, a8b.q, a8b.scale, st);
    lin8(a8b, l.sd.f8, out, nullptr, M, st);
  }
}

// xr += MoE(post_attention_layernorm(xr))
void Model::moe_layer(Q36Layer& l, bf16* xr, int M) {
  const int R = M * TOPK;
  k_rmsnorm_fp8(xr, l.ln2, M, h, a8.q, a8.scale, st);
  if (M > 32) gemm_bf16(h, l.router, rlog, M, RN, HID, st);
  else k_gemv_bf16(h, l.router, M, RN, HID, rlog, st);
  q36k::route(rlog, M, m_idx, m_wt, m_sg, st);
  shared_expert(l, M, shx);
  Q36Experts& ex = l.ex;
  if (!exact_rows(M) && ex.sf13) {  // fast: NVFP4 W4A4 on the CUTLASS grouped GEMM
    q36k::moe_sort(m_idx, R, 128, m_offs, m_perm, m_inv, m_tiles, m_ntiles, st);
    q36k::fast_setup(m_offs, HID, m_sfo13, m_cnt, st);
    q36k::fast_setup(m_offs, MI, m_sfo2, m_cnt, st);
    q36k::fast_quant(h, HID, m_perm, TOPK, m_idx, m_perm, m_offs, m_sfo13, ex.gin13, R, HID, m_aq, m_sfa, st);
    MoeGemmArgs g;
    g.E = NE, g.cnt = m_cnt, g.offs = m_offs, g.A = m_aq, g.SFA = m_sfa;
    g.N = 2 * MI, g.K = HID, g.sfoff = m_sfo13, g.W = ex.w13, g.SFW = ex.sf13, g.w_stride = ex.w13_st,
    g.sfw_stride = ex.sf13_st, g.alpha = ex.al13, g.D = gu;
    gemm_fp4_grouped(g, st);
    q36k::swiglu(gu, hh, R, st);
    q36k::fast_quant(hh, MI, nullptr, 1, m_idx, m_perm, m_offs, m_sfo2, ex.gin2, R, MI, m_aq, m_sfa, st);
    g.N = HID, g.K = MI, g.sfoff = m_sfo2, g.W = ex.w2, g.SFW = ex.sf2, g.w_stride = ex.w2_st, g.sfw_stride = ex.sf2_st,
    g.alpha = ex.al2, g.D = ye;
    gemm_fp4_grouped(g, st);
  } else {  // exact grouped GEMMs (bf16 activations), ink_model.cu's tile choice
    static const int gv_max = env_int("Q36_GEMV_MAX", 16), big_min = env_int("Q36_MOE_BIG", 32);
    const bool gv = M <= gv_max;
    const int avg = R / NE;
    const bool bigt = !gv && avg >= big_min;
    const int PM = M <= 1 ? 1 : M <= 4 ? 2 : M <= 16 ? 4 : 8;
    const int NB = avg <= 8 ? 1 : avg <= 16 ? 2 : avg <= 32 ? 4 : 8, TM = gv ? PM : bigt ? 128 : 8 * NB;
    const int maxtiles = (M <= TM ? 0 : R / TM) + std::min(R, NE);
    q36k::moe_sort(m_idx, R, TM, m_offs, m_perm, m_inv, m_tiles, m_ntiles, st);
    q36k::MoeGemm a;
    a.tiles = m_tiles, a.ntiles = m_ntiles;
    a.W = ex.w13, a.S = ex.s13, a.rs = ex.rs13, a.w_stride = ex.w13_st, a.s_stride = ex.s13_st;
    a.N = 2 * MI, a.K = HID, a.fp4 = ex.fp4;
    a.X = h, a.ldx = HID, a.rowmap = m_perm, a.rowdiv = TOPK;
    if (bigt) {
      a.Y = hh;
      q36k::moe_gemm2(a, true, maxtiles, st);
    } else if (gv) {
      a.Y = hh, a.swi = 1;
      q36k::moe_gemv(a, PM, maxtiles, st);
      a.swi = 0;
    } else {
      a.Y = gu;
      q36k::moe_gemm(a, NB, maxtiles, st);
      q36k::swiglu(gu, hh, R, st);
    }
    a.W = ex.w2, a.S = ex.s2, a.rs = ex.rs2, a.w_stride = ex.w2_st, a.s_stride = ex.s2_st;
    a.N = HID, a.K = MI;
    a.X = hh, a.ldx = MI, a.rowmap = nullptr, a.rowdiv = 1, a.Y = ye;
    if (bigt) q36k::moe_gemm2(a, false, maxtiles, st);
    else if (gv) q36k::moe_gemv(a, PM, maxtiles, st);
    else q36k::moe_gemm(a, NB, maxtiles, st);
  }
  q36k::combine(ye, m_wt, m_inv, shx, m_sg, xr, M, st);
}

int Model::forward(const StepHost& hs) {
  int M = (int)hs.tokens.size(), ns = (int)hs.seq_slot.size(), nl = (int)hs.logit_rows.size();
  if (M > max_rows || nl > max_logits) DIE("step too large: %d rows, %d logits", M, nl);
  int si = stage_i++ % NSTAGE;
  CK(cudaEventSynchronize(stage_ev[si]));
  int* p = h_pinned[si];
  auto put = [&](int* dst, const std::vector<int>& v) {
    memcpy(p, v.data(), v.size() * 4);
    CK(cudaMemcpyAsync(dst, p, v.size() * 4, cudaMemcpyHostToDevice, st));
    p += v.size();
  };
  put(d_tok, hs.tokens);
  put(d_rowseq, hs.row_seq);
  put(d_rowpos, hs.row_pos);
  put(d_seqslot, hs.seq_slot);
  put(d_seqrow0, hs.seq_row0);
  put(d_seqctx0, hs.seq_ctx0);
  put(d_lrows, hs.logit_rows);
  put(d_seqspec, hs.seq_spec);
  put(d_seqnpend, hs.seq_npend);
  static const int chunk_min = env_int("GDN_CHUNK_MIN", 64);
  {
    std::vector<int> r0(ns), T(ns);
    std::vector<char> el(ns);
    h_seqchunk.assign(ns, 0);
    for (int s = 0; s < ns; s++) {
      r0[s] = hs.seq_row0[s];
      T[s] = hs.seq_row0[s + 1] - hs.seq_row0[s];
      el[s] = chunk_min > 0 && T[s] >= chunk_min && !hs.seq_spec[s] && !hs.seq_npend[s];
      h_seqchunk[s] = el[s];
    }
    put(d_seqchunk, h_seqchunk);
    gchunk.plan(r0, T, el, st);
  }
  memcpy(h_bt_pinned[si], h_block_table.data(), h_block_table.size() * 4);
  CK(cudaMemcpyAsync(block_table, h_bt_pinned[si], h_block_table.size() * 4, cudaMemcpyHostToDevice, st));
  sd.M = M;
  sd.nseq = ns;
  sd.row_seq = d_rowseq;
  sd.row_pos = d_rowpos;
  sd.seq_slot = d_seqslot;
  sd.seq_row0 = d_seqrow0;
  sd.seq_ctx0 = d_seqctx0;
  sd.block_table = block_table;
  sd.seq_spec = d_seqspec;
  sd.seq_npend = d_seqnpend;
  sd.seq_chunked = d_seqchunk;
  sd.max_pages = max_pages;
  sd.max_T = 0;
  sd.row_rope3 = nullptr;
  sd.row_rope3s = nullptr;
  if (!hs.rope3.empty()) {
    put(d_rope3, hs.rope3);
    sd.row_rope3 = d_rope3;
  }
  attn.plan(hs, n_sm);
  attn.upload(st);
  CK(cudaEventRecord(stage_ev[si], st));
  last_tokens = hs.tokens;
  static const int graph_on = env_int("Q36_GRAPH", 0), graph_rows = env_int("Q36_GRAPH_ROWS", 16);
  static FILE* ldump = getenv("Q36_LDUMP") ? fopen(getenv("Q36_LDUMP"), "wb") : nullptr;
  const bool use_graph = graph_on && !ldump && M <= graph_rows && gchunk.n_seqs == 0 && hs.emb.empty();
  auto issue = [&, M, nl] {
  k_embed(d_tok, embed, x, M, st);
  for (const EmbRun& e : hs.emb)
    CK(cudaMemcpyAsync(x + (size_t)e.row * HID, e.src, (size_t)e.n * HID * 2, cudaMemcpyHostToDevice, st));
  int ia = 0, ig = 0;
  // Q36_LDUMP=<file> (debug): append the residual stream [M][HID] bf16 after every token mixer and every MoE block
  std::vector<bf16> dbuf;
  auto dump = [&] {
    if (!ldump) return;
    dbuf.resize((size_t)M * HID);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(dbuf.data(), x, dbuf.size() * 2, cudaMemcpyDeviceToHost));
    fwrite(&M, 4, 1, ldump);
    fwrite(dbuf.data(), 2, dbuf.size(), ldump);
    fflush(ldump);
  };
  for (int i = 0; i < n_layers; i++) {
    Q36Layer& l = L[i];
    if (l.gdn) gdn_layer(l, M, ig++);
    else attn_layer(l, x, M, sd, attn, ia++);
    dump();
    moe_layer(l, x, M);
    dump();
  }
  if (has_mtp) q36k::rmsnorm(x, HID, fnorm, M, hfin, HID, st);  // every row: the MTP head's hidden input
  if (nl) {
    k_gather_rows(x, d_lrows, nl, xl, st);
    k_rmsnorm_fp8(xl, fnorm, nl, h, a8.q, a8.scale, st);
    if (exact_rows(nl)) linx8(h, lm_head, logits, nullptr, nl, st);
    else lin8(a8, lm_head, logits, nullptr, nl, st);
    k_argmax(logits, nl, d_argmax, st);
  }
  };
  if (use_graph) graph_run({0, M, ns, nl, attn.n_items, attn.n_comb, sd.row_rope3 ? 1 : 0, 0}, issue);
  else issue();
  return nl;
}

// CUDA graph cache (fn_model.cu's): the first sighting of a key runs directly (lazy scratch allocations happen outside
// a capture), the second captures, later ones replay. Every kernel reads its per-step data from device buffers at fixed
// addresses and its launch shape is in the key.
void Model::graph_run(const GraphKey& k, const std::function<void()>& issue) {
  static const int cap = env_int("Q36_GRAPH_CAP", 128);
  GraphEnt& e = graphs[k];
  e.used = ++graph_tick;
  if (!e.ex) {
    if (++e.seen < 2) return issue();
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    issue();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&e.ex, g, 0));
    CK(cudaGraphDestroy(g));
    graph_captures++;
    int live = 0;
    for (auto& kv : graphs) live += kv.second.ex != nullptr;
    if (live > cap || graphs.size() > 8u * cap) {
      CK(cudaStreamSynchronize(st));
      GraphEnt* lru = nullptr;
      for (auto& kv : graphs)
        if (kv.second.ex && &kv.second != &e && (!lru || kv.second.used < lru->used)) lru = &kv.second;
      if (live > cap && lru) {
        CK(cudaGraphExecDestroy(lru->ex));
        lru->ex = nullptr;
        lru->seen = 0;
      }
      for (auto it = graphs.begin(); it != graphs.end();)
        it = it->second.ex ? std::next(it) : graphs.erase(it);
    }
  }
  CK(cudaGraphLaunch(e.ex, st));
  graph_replays++;
}

// ------------------------------------------------------------------------------------------------ MTP
void Model::mtp_run(const StepHost& mh, const std::vector<int>& src, bool tok_from_am, bool want_logits) {
  const int M = (int)mh.tokens.size(), ns = (int)mh.seq_slot.size();
  if (!M) return;
  if (M > max_rows) DIE("mtp pass of %d rows > max_rows", M);
  int si = mstage_i++ % NSTAGE;
  CK(cudaEventSynchronize(mstage_ev[si]));
  int* p = mh_pinned[si];
  auto put = [&](int* dst, const std::vector<int>& v) {
    memcpy(p, v.data(), v.size() * 4);
    CK(cudaMemcpyAsync(dst, p, v.size() * 4, cudaMemcpyHostToDevice, st));
    p += v.size();
  };
  if (!tok_from_am) put(md_tok, mh.tokens);
  put(md_rowseq, mh.row_seq);
  put(md_rowpos, mh.row_pos);
  put(md_seqslot, mh.seq_slot);
  put(md_seqrow0, mh.seq_row0);
  put(md_seqctx0, mh.seq_ctx0);
  if (!src.empty()) put(md_src, src);
  mattn.plan(mh, n_sm);
  mattn.upload(st);
  CK(cudaEventRecord(mstage_ev[si], st));
  msd = sd;
  msd.M = M;
  msd.nseq = ns;
  msd.row_seq = md_rowseq;
  msd.row_pos = md_rowpos;
  msd.seq_slot = md_seqslot;
  msd.seq_row0 = md_seqrow0;
  msd.seq_ctx0 = md_seqctx0;
  msd.seq_spec = msd.seq_npend = msd.seq_chunked = md_zero;
  msd.block_table = block_table;
  msd.max_pages = max_pages;
  msd.row_rope3 = msd.row_rope3s = nullptr;  // text positions (drafts only)
  static const int graph_on = env_int("Q36_GRAPH", 0), graph_rows = env_int("Q36_GRAPH_ROWS", 16);
  auto issue = [&, M] {
  if (tok_from_am) CK(cudaMemcpyAsync(md_tok, md_am, M * 4, cudaMemcpyDeviceToDevice, st));
  if (!src.empty()) q36k::gather_hid(md_src, hfin, mtp_prev, M, mtp_hin, st);
  else CK(cudaMemcpyAsync(mtp_hin, mtp_h, (size_t)M * HID * 2, cudaMemcpyDeviceToDevice, st));
  // fc(cat(norm_e(embed(token)), norm_h(hidden)))
  k_embed(md_tok, embed, mtp_e, M, st);
  q36k::rmsnorm(mtp_e, HID, mtp.ne, M, mtp_cat, 2 * HID, st);
  q36k::rmsnorm(mtp_hin, HID, mtp.nh, M, mtp_cat + HID, 2 * HID, st);
  if (exact_rows(M)) {
    linx8(mtp_cat, mtp.fc, mtp_x, nullptr, M, st);
  } else {
    k_quant_fp8(mtp_cat, M, 2 * HID, a8.q, a8.scale, st);
    lin8(a8, mtp.fc, mtp_x, nullptr, M, st);
  }
  attn_layer(mtp.l, mtp_x, M, msd, mattn, (int)kc.size() - 1);
  moe_layer(mtp.l, mtp_x, M);
  q36k::rmsnorm(mtp_x, HID, mtp.norm, M, mtp_h, HID, st);  // the drafts' logits input and the next pass's hidden
  if (want_logits) {
    if (exact_rows(M)) {
      linx8(mtp_h, mtp.lm, logits, nullptr, M, st);
    } else {
      k_quant_fp8(mtp_h, M, HID, a8.q, a8.scale, st);
      lin8(a8, mtp.lm, logits, nullptr, M, st);
    }
    q36k::argmax_n(logits, M, mtp.lm.N, md_am, st);
  }
  };
  if (graph_on && M <= graph_rows)
    graph_run({1, M, ns, (int)src.empty() | (int)tok_from_am << 1 | (int)want_logits << 2, mattn.n_items, mattn.n_comb, 0, 0},
              issue);
  else issue();
}

void Model::mtp_append(const int* rows, const int* pos, const int* slot, int n) {
  if (!has_mtp || !n) return;
  StepHost mh;
  std::vector<int> src, pslot, prow, toks;
  for (int i = 0; i < n;) {
    int j = i;
    while (j < n && slot[j] == slot[i]) j++;
    toks.clear();
    int first = -1;
    for (int k = i; k < j; k++) {
      if (pos[k] < 1) continue;
      if (first < 0) first = pos[k] - 1;
      toks.push_back(last_tokens[rows[k]]);
      src.push_back(k > i ? rows[k - 1] : -1 - slot[i]);
    }
    if (!toks.empty()) mh.add(slot[i], first, toks.data(), (int)toks.size(), 0);
    pslot.push_back(slot[i]);
    prow.push_back(rows[j - 1]);
    i = j;
  }
  mtp_run(mh, src, false, false);
  // the last committed row's hidden becomes the slot's MTP input for the next row (after the pass read the old one)
  int si = mstage_i++ % NSTAGE;
  CK(cudaEventSynchronize(mstage_ev[si]));
  int* p = mh_pinned[si];
  memcpy(p, pslot.data(), pslot.size() * 4);
  memcpy(p + pslot.size(), prow.data(), prow.size() * 4);
  CK(cudaMemcpyAsync(md_pslot, p, pslot.size() * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(md_prow, p + pslot.size(), prow.size() * 4, cudaMemcpyHostToDevice, st));
  CK(cudaEventRecord(mstage_ev[si], st));
  q36k::scatter_prev(md_pslot, md_prow, hfin, (int)pslot.size(), mtp_prev, st);
}

void Model::mtp_draft(const int* slot, const int* pos, const int* bonus, int S, int k, int* out, int* nd) {
  if (!has_mtp) DIE("mtp_draft without MTP");
  // Q36_DRAFT_WIDE_N / Q36_DRAFT_WIDE_DEPTH: above that many decoders, fewer drafts per cycle (verify rows cost more
  // than they bring under load; Flash-Next's DRAFT_WIDE_*). Default off: 3 drafts always, as vLLM's recipe.
  static const int wide_n = env_int("Q36_DRAFT_WIDE_N", 1 << 30), wide_depth = env_int("Q36_DRAFT_WIDE_DEPTH", 2);
  const int kstride = k;
  if (S > wide_n) k = std::max(1, std::min(k, wide_depth));
  std::vector<int> am((size_t)k * S);
  for (int it = 0; it < k; it++) {
    StepHost mh;
    std::vector<int> src;
    for (int s = 0; s < S; s++) {
      int t = it == 0 ? bonus[s] : 0;
      mh.add(slot[s], pos[s] - 1 + it, &t, 1, 1);
      if (it == 0) src.push_back(-1 - slot[s]);
    }
    mtp_run(mh, src, it > 0, true);
    CK(cudaMemcpyAsync(am.data() + (size_t)it * S, md_am, S * 4, cudaMemcpyDeviceToHost, st));
  }
  CK(cudaStreamSynchronize(st));
  for (int s = 0; s < S; s++)
    for (int it = 0; it < k; it++) out[(size_t)s * kstride + it] = am[(size_t)it * S + s];
  if (nd)
    for (int s = 0; s < S; s++) nd[s] = k;
}

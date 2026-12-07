// Inkling 2 Mini on GB10: loading and the step (see ink_model.h; study log the development notes).
#include "ink_model.h"

#include <climits>
#include <cstring>
#include <fstream>
#include <sstream>

#include "gemm.h"
#include "ink_kernels.h"
#include "json.h"
#include "ckpt.h"

using namespace ink;

namespace {
float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
constexpr int SPLIT_ROWS = 256, MAX_SPLIT = inkk::SPLIT_MAX;
int visit_of(int l, int pass) { return l < LOOP0 ? l : l < LOOP1 ? LOOP0 + (pass - 1) * NLOOP + (l - LOOP0) : l + (PASSES - 1) * NLOOP; }
}  // namespace

void InkModel::load(const std::string& dir, int max_rows_, int max_logits_, int max_slots_, size_t kv_bytes, int n_snap_) {
  max_rows = max_rows_;
  max_logits = max_logits_;
  max_slots = max_slots_;
  n_snap = n_snap_;
  kv8 = env_int("KV8", 0) != 0;
  max_ctx = cdiv(env_int("MAX_CTX", 131072), KPAGE) * KPAGE;
  max_chunk = max_rows;
  max_pages = max_ctx / KPAGE;
  n_pages = (int)(kv_bytes / ((size_t)KPAGE * NGLOB * KVC * 2 * kv_esz()));
  h_block_table.assign((size_t)max_slots * max_pages, 0);
  init(dir);
}

void InkModel::load_linear(const std::string& dir, int max_rows_, int max_logits_, int max_slots_, int max_ctx_,
                           int max_chunk_) {
  max_rows = max_rows_;
  max_logits = max_logits_;
  max_slots = max_slots_;
  n_snap = 0;
  kv8 = env_int("KV8", 0) != 0;
  max_ctx = cdiv(max_ctx_, KPAGE) * KPAGE;
  max_chunk = std::min(max_chunk_, max_rows);
  max_pages = max_ctx / KPAGE;
  n_pages = max_slots * max_pages;
  h_block_table.resize((size_t)n_pages);
  for (int i = 0; i < n_pages; i++) h_block_table[i] = i;
  init(dir);
}

void InkModel::init(const std::string& dir_) {
  dir = dir_;
  max_logits = std::max(1, max_logits);
  ring_cap = (WIN - 1 + inkk::RING_DIRECT + 1 + 31) / 32 * 32;  // 1088: longer chunks go through the step scratch
  fast = env_int("INK_FAST", 0) != 0;
  w8 = env_int("INK_W8", 0) != 0;
  head8 = env_int("INK_HEAD8", 0) != 0;
  if (kv8 && !att_mma) DIE("inkling: KV8=1 needs the tensor-core attention (INK_ATT_MMA=1)");
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  inkk::init();
  gemm_init(64 << 20);
  {  // config sanity
    // a GGUF (sparkload, preview): converted at load (ckpt.h); config.json comes from CONFIG_DIR (run.sh: SNAP)
    const bool gguf = dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0;
    const char* cdir = getenv("CONFIG_DIR");
    if (gguf && !(cdir && *cdir)) DIE("inkling: a .gguf needs CONFIG_DIR=<an Inkling-2-Mini directory> for config.json");
    std::ifstream f((gguf ? std::string(cdir) : dir) + "/config.json");
    std::stringstream ss;
    ss << f.rdbuf();
    JVal root = JParse(ss.str()).parse();
    const JVal& c = root.has("text_config") ? root["text_config"] : root;
    if (c["hidden_size"].i() != D || c["num_hidden_layers"].i() != NL || c["num_attention_heads"].i() != H ||
        c["num_key_value_heads"].i() != HKV || c["n_routed_experts"].i() != NE || c["intermediate_size"].i() != INTER ||
        c["unpadded_vocab_size"].i() != VU || c["loop_config"]["core_start"].i() != LOOP0 ||
        c["loop_config"]["core_end"].i() != LOOP1 || c["loop_config"]["num_passes"].i() != PASSES)
      DIE("inkling: unexpected config in %s", dir.c_str());
  }
  Checkpoint sf;
  if (dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0) {
    if (!Checkpoint::convert_on()) DIE("%s: a GGUF loads only with CONVERT=1 (load-time conversion, preview)", dir.c_str());
    sf.open_virtual(dir);
  }
  else sf.open_file(dir + "/model-00001-of-00001.safetensors");
  auto get = [&](const std::string& n) -> const STensor& { return sf.get(n); };
  auto up_raw = [&](const std::string& n, const char* dtype) -> uint8_t* {
    const STensor& t = get(n);
    if (dtype && t.dtype != dtype) DIE("%s: dtype %s, expected %s", n.c_str(), t.dtype.c_str(), dtype);
    uint8_t* p = dalloc<uint8_t>(t.bytes);
    CK(cudaMemcpy(p, t.data, t.bytes, cudaMemcpyHostToDevice));
    weight_bytes += t.bytes;
    sf.release(t);
    return p;
  };
  auto host_f32 = [&](const std::string& n) {
    const STensor& t = get(n);
    std::vector<float> v(t.numel());
    if (t.dtype == "F32") memcpy(v.data(), t.data, t.bytes);
    else if (t.dtype == "BF16") for (size_t i = 0; i < v.size(); i++) v[i] = bf2f(((const uint16_t*)t.data)[i]);
    else DIE("%s: dtype %s", n.c_str(), t.dtype.c_str());
    return v;
  };
  auto up_f32 = [&](const std::string& n) -> float* {
    auto v = host_f32(n);
    float* p = dalloc<float>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
  };
  auto up_b16 = [&](const std::string& n) -> bf16* { return (bf16*)up_raw(n, "BF16"); };
  const std::string P = "model.llm.";
  {  // embed and head (head rows padded to VPAD; rows >= VU are the checkpoint's padding, never used)
    embed = up_b16(P + "embed.weight");
    embed_norm = up_b16(P + "embed_norm.weight");
    final_norm = up_b16(P + "norm.weight");
    final_q = up_f32(P + "attn_res.output_query");
    const STensor& u = get(P + "unembed.weight");
    if (u.dtype != "BF16" || u.shape[0] < VPAD || u.shape[1] != D) DIE("unembed shape");
    unembed = dalloc<bf16>((size_t)VPAD * D);
    CK(cudaMemcpy(unembed, u.data, (size_t)VPAD * D * 2, cudaMemcpyHostToDevice));
    weight_bytes += (size_t)VPAD * D * 2;
    sf.release(u);
    if (head8) {
      unembed8 = dalloc<uint8_t>((size_t)VPAD * D); su8 = dalloc<float>(VPAD);
      inkk::w8_quant(unembed, VPAD, D, unembed8, su8, 0);
      CK(cudaDeviceSynchronize());
    }
  }
  {
    auto q = host_f32(P + "middle_cycle_cross_pass_queries");      // [2n][D]: (q, mlp) per loop layer
    auto kv = host_f32(P + "middle_cycle_cross_pass_kv_queries");  // [2n][D]: (k, v)
    std::vector<float> m((size_t)NLOOP * 4 * D);
    for (int i = 0; i < NLOOP; i++) {
      memcpy(&m[((size_t)i * 4 + 0) * D], &q[(size_t)(2 * i) * D], D * 4);
      memcpy(&m[((size_t)i * 4 + 1) * D], &kv[(size_t)(2 * i) * D], D * 4);
      memcpy(&m[((size_t)i * 4 + 2) * D], &kv[(size_t)(2 * i + 1) * D], D * 4);
      memcpy(&m[((size_t)i * 4 + 3) * D], &q[(size_t)(2 * i + 1) * D], D * 4);
    }
    msgq = dalloc<float>(m.size());
    CK(cudaMemcpy(msgq, m.data(), m.size() * 4, cudaMemcpyHostToDevice));
  }
  L.resize(NL);
  for (int l = 0; l < NL; l++) {
    InkLayer& y = L[l];
    const std::string p = P + "layers." + std::to_string(l) + ".", a = p + "attn.";
    y.global = is_global(l);
    y.loop = is_loop(l);
    if (l > 0) y.attn_q = up_f32(P + "attn_res.attn_queries." + std::to_string(l - 1));
    y.mlp_q = up_f32(P + "attn_res.mlp_queries." + std::to_string(l));
    if (y.global) {
      y.norm_q = up_b16(p + "q_input_norm.weight");
      y.norm_k = up_b16(p + "k_input_norm.weight");
      y.norm_v = up_b16(p + "v_input_norm.weight");
    } else {
      y.norm_q = y.norm_k = y.norm_v = up_b16(p + "attn_norm.weight");
    }
    y.post_norm = up_b16(p + "mlp_norm.weight");
    std::vector<std::string> names = {a + "wq_du.weight", a + "gate_attn.weight", a + "wr_du.weight",
                                      a + "attn_sink_proj.weight", a + "wk_dv.weight"};
    if (y.global) names.push_back(a + "k_sconv.weight_proj");
    names.push_back(a + "wv_dv.weight");
    if (y.global) names.push_back(a + "v_sconv.weight_proj");
    size_t rows = 0;
    for (auto& n : names) {
      const STensor& t = get(n);
      if (t.dtype != "BF16" || t.shape[1] != D) DIE("%s shape", n.c_str());
      rows += t.shape[0];
    }
    y.nk = y.global ? KVC + 4 * HKV : KVC;
    if (rows != (size_t)NQ + 2 * y.nk) DIE("layer %d: Wqkv rows %zu", l, rows);
    y.Wqkv = dalloc<bf16>(rows * D);
    size_t off = 0;
    for (auto& n : names) {
      const STensor& t = get(n);
      CK(cudaMemcpy(y.Wqkv + off, t.data, t.bytes, cudaMemcpyHostToDevice));
      off += t.bytes / 2;
      weight_bytes += t.bytes;
      sf.release(t);
    }
    y.Wo = up_b16(a + "wo_ud.weight");
    if (w8) {
      y.Wqkv8 = dalloc<uint8_t>(rows * D); y.sqkv = dalloc<float>(rows);
      y.Wo8 = dalloc<uint8_t>((size_t)D * QC); y.so = dalloc<float>(D);
      inkk::w8_quant(y.Wqkv, (int)rows, D, y.Wqkv8, y.sqkv, 0);
      inkk::w8_quant(y.Wo, D, QC, y.Wo8, y.so, 0);
      CK(cudaDeviceSynchronize());
    }
    y.qscale = up_f32(a + "q_l2_clip.scale");
    y.rscale = up_f32(a + "rel_l2_clip.scale");
    {
      auto pj = host_f32(a + "rel_logits_proj.proj");  // [DR][REL] -> [REL][DR]
      std::vector<float> t((size_t)REL * DR);
      for (int j = 0; j < DR; j++)
        for (int d = 0; d < REL; d++) t[(size_t)d * DR + j] = pj[(size_t)j * REL + d];
      y.projT = dalloc<float>(t.size());
      CK(cudaMemcpy(y.projT, t.data(), t.size() * 4, cudaMemcpyHostToDevice));
    }
    if (y.global) {
      y.kconv = up_f32(a + "k_sconv.static_w");
      y.vconv = up_f32(a + "v_sconv.static_w");
    } else {
      y.kconv = up_f32(a + "k_sconv.weight");
      y.vconv = up_f32(a + "v_sconv.weight");
    }
    y.aconv = up_f32(p + "attn_sconv.weight");
    y.mconv = up_f32(p + "mlp_sconv.weight");
    y.router = up_b16(p + "mlp.gate.weight");
    y.rbias = up_f32(p + "mlp.gate.bias");
    auto experts = [&](const std::string& n, InkExperts& x) {
      const STensor& w = get(n + "_weight");
      const STensor& s = get(n + "_weight_scale");
      x.fp4 = w.dtype == "U8";
      x.N = (int)w.shape[1];
      x.K = x.fp4 ? (int)w.shape[2] * 2 : (int)w.shape[2];
      if (w.shape[0] != NE) DIE("%s experts", n.c_str());
      if (x.fp4) {
        if (s.dtype != "F8_E4M3" || s.shape[2] * 16 != x.K) DIE("%s: NVFP4 scales", n.c_str());
        auto den = host_f32(n + "_weight_outer_scale_denominator");
        if (den.size() != 1 || den[0] != 2688.f) DIE("%s: outer scale denominator %g", n.c_str(), den[0]);
        auto amax = host_f32(n + "_weight_amax");
        std::vector<float> gs(NE);
        for (int e = 0; e < NE; e++) gs[e] = amax[e] / den[0];
        x.gs = dalloc<float>(NE);
        CK(cudaMemcpy(x.gs, gs.data(), NE * 4, cudaMemcpyHostToDevice));
      } else {
        if (w.dtype != "F8_E4M3" || s.dtype != "U8" || s.shape[2] * 32 != x.K) DIE("%s: MXFP8 scales", n.c_str());
        std::vector<float> one(NE, 1.f);
        x.gs = dalloc<float>(NE);
        CK(cudaMemcpy(x.gs, one.data(), NE * 4, cudaMemcpyHostToDevice));
      }
      x.w_stride = w.bytes / NE;
      x.s_stride = s.bytes / NE;
      x.w = up_raw(n + "_weight", nullptr);
      x.s = up_raw(n + "_weight_scale", nullptr);
    };
    experts(p + "mlp.experts.w13", y.w13);
    experts(p + "mlp.experts.w2", y.w2);
    if (fast && y.w13.fp4) {
      y.w13_sfs = sf_bytes(y.w13.N, y.w13.K);
      y.w2_sfs = sf_bytes(y.w2.N, y.w2.K);
      y.w13_sf = dalloc<uint8_t>(NE * y.w13_sfs);
      y.w2_sf = dalloc<uint8_t>(NE * y.w2_sfs);
      CK(cudaMemset(y.w13_sf, 0, NE * y.w13_sfs));
      CK(cudaMemset(y.w2_sf, 0, NE * y.w2_sfs));
      for (int e = 0; e < NE; e++) {
        inkk::sf_reorder(y.w13.s + e * y.w13.s_stride, y.w13.N, y.w13.K, y.w13_sf + e * y.w13_sfs, 0);
        inkk::sf_reorder(y.w2.s + e * y.w2.s_stride, y.w2.N, y.w2.K, y.w2_sf + e * y.w2_sfs, 0);
      }
      CK(cudaDeviceSynchronize());
    }
    if (y.w13.N != 2 * INTER || y.w13.K != D || y.w2.N != D || y.w2.K != INTER) DIE("layer %d expert shapes", l);
    if (y.loop) {
      auto gate = [&](const std::string& n) {
        return InkGate{up_b16(n + ".down_weight"), up_b16(n + ".forget_weight"), up_b16(n + ".gain_weight")};
      };
      y.gq = gate(p + "controllers.attn");
      y.gk = gate(p + "controllers.k");
      y.gv = gate(p + "controllers.v");
      y.gm = gate(p + "controllers.mlp");
    }
  }
  // caches
  kc.assign(NAPPS, nullptr);
  vc.assign(NAPPS, nullptr);
  sidx.assign(NAPPS, -1);
  // per sliding app: the slots' rings, then max_rows rows of step scratch
  const size_t rowb = (size_t)KVC * kv_esz(), ring_app = ((size_t)max_slots * ring_cap + max_rows) * rowb;
  const size_t snap_app = (size_t)n_snap * SNAP_RING * rowb, page_app = (size_t)n_pages * KPAGE * rowb;
  ringk = dalloc<uint8_t>(NSLIDE * ring_app);
  ringv = dalloc<uint8_t>(NSLIDE * ring_app);
  if (n_snap) {
    srk = dalloc<uint8_t>(NSLIDE * snap_app);
    srv = dalloc<uint8_t>(NSLIDE * snap_app);
  }
  int ns = 0;
  for (int l = 0; l < NL; l++)
    for (int p = 1; p <= PASSES; p++) {
      if (p > 1 && !is_loop(l)) continue;
      const int ap = app_of(l, p);
      if (is_global(l)) {
        kc[ap] = dalloc<uint8_t>(page_app);
        vc[ap] = dalloc<uint8_t>(page_app);
      } else {
        sidx[ap] = ns;
        kc[ap] = ringk + ns * ring_app;
        vc[ap] = ringv + ns * ring_app;
        ns++;
      }
    }
  if (ns != NSLIDE) DIE("inkling: %d sliding apps", ns);
  const size_t kvb = 2 * NGLOB * page_app, ringb = 2 * NSLIDE * ring_app, snapb = 2 * NSLIDE * snap_app;
  const size_t skv = (size_t)(max_slots + n_snap) * NAPPS * 3;
  st_k = dalloc<float>(skv * KVC);
  st_v = dalloc<float>(skv * KVC);
  st_a = dalloc<float>(skv * D);
  st_m = dalloc<float>(skv * D);
  slot_len.assign(max_slots + n_snap, 0);
  for (int s = 0; s < max_slots + n_snap; s++) reset_slot(s);
  CK(cudaStreamSynchronize(st));
  // scratch
  const size_t T = max_rows, R = T * TOPK, TD = T * D;
  blocks = dalloc<float>(4 * TD);
  hbuf = dalloc<float>(TD); resid = dalloc<float>(TD); pre_h = dalloc<float>(TD); prev_blk = dalloc<float>(TD);
  prev_h = dalloc<float>(TD); aout = dalloc<float>(3 * TD); msg = dalloc<float>(4 * TD); gated = dalloc<float>(3 * TD);
  mlp_in = dalloc<float>(TD); xmf = dalloc<float>(TD); ymoe = dalloc<float>(TD);
  xq = dalloc<bf16>(TD); xk = dalloc<bf16>(TD); xv = dalloc<bf16>(TD); xm = dalloc<bf16>(TD);
  G = dalloc<bf16>(T * (NQ + 2 * (KVC + 32)));
  Gk = dalloc<bf16>(T * (KVC + 32));
  Gv = dalloc<bf16>(T * (KVC + 32));
  qf = dalloc<float>(T * H * DH);
  rs = dalloc<float>(T * H * DR);
  if (T > 64 && env_int("INK_HILO", 0)) {
    hl_a = dalloc<bf16>(2 * T * 2 * D);
    hl_o = dalloc<float>(2 * TD);
    hl_o2 = dalloc<float>(2 * TD);
  }
  dd = dalloc<float>(3 * T * RANK);
  ssqp = dalloc<float>(3 * T * 18);  // [T][16] gate-mix partials, then [T][2] gate norm factors
  apart = dalloc<float>((size_t)SPLIT_ROWS * H * MAX_SPLIT * (DH + 2));
  rlog = dalloc<float>(T * NE);
  wt = dalloc<float>(R);
  ob = dalloc<bf16>(T * QC);
  op = dalloc<bf16>(TD);
  fin = dalloc<bf16>(TD);
  fin_rows = dalloc<bf16>((size_t)max_logits * D);
  idx = dalloc<int>(R); offs = dalloc<int>(NE + 1); perm = dalloc<int>(R); inv = dalloc<int>(R);
  mtiles = dalloc<int>(3 * (R / 8 + NE + 8));
  mntiles = dalloc<int>(1);
  gu = dalloc<bf16>(R * 2 * INTER);
  hh = dalloc<bf16>(R * INTER);
  ye = dalloc<bf16>(R * D);
  if (fast) {
    a4q = dalloc<uint8_t>(R * D / 2);
    a4sf = dalloc<uint8_t>((R / 128 + NE + 1) * (size_t)cdiv(D / 16, 4) * 512);
    a4sfoff = dalloc<long long>(2 * NE);
    a4cnt = dalloc<int>(NE);
    a4alpha = dalloc<float>(2 * NE);
    a4gin = dalloc<float>(2);
    a4amax = dalloc<unsigned>(2);
  }
  logits = dalloc<float>((size_t)max_logits * VPAD);
  d_argmax = dalloc<int>(max_logits);
  h_argmax.resize(max_logits);
  const size_t tab = 4 * T + 5 * (size_t)max_slots + 2 + 2 * T + T + max_logits + 64 + (size_t)max_slots * max_pages;
  d_tab = dalloc<int>(tab);
  CK(cudaMallocHost(&h_tab, tab * 4));
  fprintf(stderr, "inkling: weights %.2f GB; K/V %s: %d global pages of %d (%.2f GB, %d positions), rings %.2f GB "
          "(%d slots x %d rows), %d snapshot rings %.2f GB; max_ctx %d, chunk %d; device total %.2f GB%s\n",
          weight_bytes / 1e9, kv8 ? "fp8" : "bf16", n_pages, KPAGE, kvb / 1e9, n_pages * KPAGE, ringb / 1e9, max_slots,
          ring_cap, n_snap, snapb / 1e9, max_ctx, max_chunk, DevMem::total() / 1e9, fast ? ", fast experts" : "");
}

void InkModel::enable_spec() {
  if (spec_on) return;
  spec_on = true;
  taps = dalloc<bf16>((size_t)max_rows * 4 * D);
  vpart = dalloc<float>((size_t)VS_TILES * 16 * H * (DH + 2));
  const size_t n = (size_t)max_slots * NAPPS * TAPE;
  tp_k = dalloc<float>(n * KVC);
  tp_v = dalloc<float>(n * KVC);
  tp_a = dalloc<float>(n * D);
  tp_m = dalloc<float>(n * D);
}

// Everything below runs on st (the stream forward() uses), so it is ordered with the steps around it.
void InkModel::copy_slot(int src, int dst) {
  const size_t kv = (size_t)NAPPS * 3 * KVC * 4, dd_ = (size_t)NAPPS * 3 * D * 4;
  CK(cudaMemcpyAsync((char*)st_k + dst * kv, (char*)st_k + src * kv, kv, cudaMemcpyDeviceToDevice, st));
  CK(cudaMemcpyAsync((char*)st_v + dst * kv, (char*)st_v + src * kv, kv, cudaMemcpyDeviceToDevice, st));
  CK(cudaMemcpyAsync((char*)st_a + dst * dd_, (char*)st_a + src * dd_, dd_, cudaMemcpyDeviceToDevice, st));
  CK(cudaMemcpyAsync((char*)st_m + dst * dd_, (char*)st_m + src * dd_, dd_, cudaMemcpyDeviceToDevice, st));
  // the sliding apps' window: positions [L - 1023, L) of the committed length L
  const int Ls = slot_len[src], lo = std::max(0, Ls - (WIN - 1));
  slot_len[dst] = Ls;
  const int rowb = (int)(KVC * kv_esz());
  const size_t ring_app = ((size_t)max_slots * ring_cap + max_rows) * rowb, snap_app = (size_t)n_snap * SNAP_RING * rowb;
  const bool ssnap = src >= max_slots, dsnap = dst >= max_slots;
  for (int w = 0; w < 2; w++) {
    const uint8_t* sp = ssnap ? (w ? srv : srk) : (w ? ringv : ringk);
    uint8_t* dp = dsnap ? (w ? srv : srk) : (w ? ringv : ringk);
    inkk::ring_copy(sp, ssnap ? snap_app : ring_app, ssnap ? SNAP_RING : ring_cap, ssnap ? src - max_slots : src, dp,
                    dsnap ? snap_app : ring_app, dsnap ? SNAP_RING : ring_cap, dsnap ? dst - max_slots : dst, lo, Ls - lo,
                    NSLIDE, rowb, st);
  }
}

void InkModel::copy_page(int src, int dst) {
  const size_t pb = (size_t)KPAGE * KVC * kv_esz();
  for (int ap = 0; ap < NAPPS; ap++) {
    if (sidx[ap] >= 0) continue;
    CK(cudaMemcpyAsync(kc[ap] + dst * pb, kc[ap] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(vc[ap] + dst * pb, vc[ap] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
  }
}

void InkModel::reset_slot(int s) {
  const size_t kv = (size_t)NAPPS * 3 * KVC, dd_ = (size_t)NAPPS * 3 * D;
  CK(cudaMemsetAsync(st_k + s * kv, 0, kv * 4, st));
  CK(cudaMemsetAsync(st_v + s * kv, 0, kv * 4, st));
  CK(cudaMemsetAsync(st_a + s * dd_, 0, dd_ * 4, st));
  CK(cudaMemsetAsync(st_m + s * dd_, 0, dd_ * 4, st));
  slot_len[s] = 0;
}

void InkModel::set_step(const StepHost& h) {
  T = (int)h.tokens.size();
  S = (int)h.seq_slot.size();
  if (T > max_rows || T == 0) DIE("inkling: step rows %d (max %d)", T, max_rows);
  if ((int)h.logit_rows.size() > max_logits) DIE("inkling: logit rows %zu > %d", h.logit_rows.size(), max_logits);
  h_rpos = h.row_pos;
  h_srow0.assign(h.seq_row0.begin(), h.seq_row0.begin() + S + 1);
  step_spec = false;
  for (int q = 0; q < S && spec_on; q++) step_spec = step_spec || h.seq_spec[q] != 0;
  // attention routing: sequences with >= ATT_TILE rows go to the tile kernel in tiles of 16; the rest to split-K
  static const int tile_min = env_int("INK_TILE_MIN", 4);
  static const int base_chunk = env_int("INK_SPLIT", 128);
  std::vector<int> tiles, srows;
  int nsg = 1, nss = 1;
  for (int s = 0; s < S; s++) {
    const int r0 = h.seq_row0[s], n = h.seq_row0[s + 1] - r0;
    const bool spec = spec_on && h.seq_spec[s] != 0;
    if (n > max_chunk) DIE("inkling: %d rows of one sequence in a step (max_chunk %d)", n, max_chunk);
    if (h.seq_ctx0[s] + n > max_ctx) DIE("inkling: context %d > max_ctx %d", h.seq_ctx0[s] + n, max_ctx);
    if (spec && n > TAPE) DIE("inkling: a verify block of %d rows (max %d)", n, TAPE);
    slot_len[h.seq_slot[s]] = h.seq_ctx0[s] + (spec ? 0 : n);  // a verify block commits nothing until its verdict
    // Verify rows take the per-row path when they must equal one-row decode steps bit for bit (exact). With
    // INK_VERIFY_TILE (default: on under KV8 / INK_W8, the `fast` preset) a verify block of >= 2 rows is one attention
    // tile: its K/V are read once, not once per row (the target still verifies every token, under that kernel).
    static const int vt_env = env_int("INK_VERIFY_TILE", -1);
    // ... from INK_VERIFY_TILE_MIN (4) verify blocks in the step: a lone block's tile is 8 thread blocks walking all
    // the keys serially, slower than split-K (fast, 16k, one stream: 72 vs 50 ms per cycle).
    static const int vt_min = env_int("INK_VERIFY_TILE_MIN", 4);
    int nspec = 0;
    for (int q = 0; q < S; q++) nspec += h.seq_spec[q] != 0;
    const bool vtile = (vt_env >= 0 ? vt_env != 0 : (kv8 || w8)) && nspec >= vt_min;
    const bool per_row = spec ? (!vtile || n < 2) : n < tile_min;
    if ((int)srows.size() + n <= SPLIT_ROWS && per_row) {
      for (int i = 0; i < n; i++) {
        const int pos = h.row_pos[r0 + i];
        srows.push_back(r0 + i);
        nsg = std::max(nsg, cdiv(pos + 1, inkk::split_chunk(pos + 1, base_chunk)));
        const int ks = std::min(WIN, pos + 1);
        nss = std::max(nss, cdiv(ks, inkk::split_chunk(ks, base_chunk)));
      }
    } else {
      const int ts = att_mma ? 32 : 16;
      for (int i = 0; i < n; i += ts) { tiles.push_back(r0 + i); tiles.push_back(std::min(ts, n - i)); }
    }
  }
  n_tiles = (int)tiles.size() / 2;
  n_srows = (int)srows.size();
  tiles_small = env_int("INK_TILE_SMALL", 1) != 0;
  for (int i = 0; i < n_tiles; i++) tiles_small = tiles_small && tiles[2 * i + 1] <= 16;
  // verify tiles (`fast` only, every tile a verify block): split each tile's keys over vs_* blocks so the step fills
  // ~INK_VSPLIT_BLOCKS thread blocks (HKV x tiles x splits), at least 256 keys per split
  vs_glob = vs_slide = 0;
  {
    static const int vs_blocks = env_int("INK_VSPLIT_BLOCKS", 384);
    bool all_spec = n_tiles > 0 && tiles_small && vs_blocks > 0;
    int kmax = 0;
    for (int i = 0; i < n_tiles && all_spec; i++) {
      const int sq = h.row_seq[tiles[2 * i]];
      all_spec = spec_on && h.seq_spec[sq] != 0;
      kmax = std::max(kmax, h.row_pos[tiles[2 * i]] + tiles[2 * i + 1]);
    }
    if (all_spec) {
      const int want = vs_blocks / (HKV * n_tiles);
      auto pick = [&](int keys) { const int n = std::min({want, VS_MAX, std::max(1, keys / 256)}); return n > 1 ? n : 0; };
      vs_glob = pick(cdiv(kmax, 1024) * 1024);  // rounded so graph keys change every 1,024 positions
      vs_slide = pick(std::min(kmax, WIN + 16));
      if ((size_t)n_tiles * std::max(vs_glob, vs_slide) > VS_TILES) vs_glob = vs_slide = 0;
    }
  }
  static const int fuse_env = env_int("INK_FUSE_ST", 1);
  fuse_st = fuse_env && T == S;
  for (int s = 0; s < S && fuse_st; s++)
    if (spec_on && h.seq_spec[s]) fuse_st = false;
  // the split grid's depth, rounded up to 8 (empty splits cost nothing) so CUDA-graph keys change every 1,024 positions
  ns_glob = std::min(MAX_SPLIT, cdiv(nsg, 8) * 8);
  ns_slide = std::min(MAX_SPLIT, cdiv(nss, 8) * 8);
  int* p = h_tab;
  auto put = [&](const int* src, int n) { int* at = p; memcpy(p, src, n * 4); p += n; return (int)(at - h_tab); };
  const int o_tok = put(h.tokens.data(), T), o_rseq = put(h.row_seq.data(), T), o_rpos = put(h.row_pos.data(), T);
  const int o_slot = put(h.seq_slot.data(), S), o_row0 = put(h.seq_row0.data(), S + 1);
  const int o_tiles = put(tiles.data(), (int)tiles.size()), o_srows = put(srows.data(), n_srows);
  const int o_l = put(h.logit_rows.data(), (int)h.logit_rows.size());
  const int o_spec = put(h.seq_spec.data(), S), o_npend = put(h.seq_npend.data(), S);
  std::vector<int> thr(S);
  any_long = false;
  for (int s = 0; s < S; s++) {
    const bool lng = h.seq_row0[s + 1] - h.seq_row0[s] > inkk::RING_DIRECT;
    thr[s] = lng ? h.seq_ctx0[s] : INT_MAX;
    any_long |= lng;
  }
  d_thr = d_tab + put(thr.data(), S);
  d_sspec = d_tab + o_spec;
  d_snpend = d_tab + o_npend;
  // the global apps' page rows of this step's sequences ([sequence][max_pages]; only the pages in use are filled in)
  const int o_bt = (int)(p - h_tab);
  for (int s = 0; s < S; s++) {
    const int np = cdiv(h.seq_ctx0[s] + h.seq_row0[s + 1] - h.seq_row0[s], KPAGE);
    memcpy(p + (size_t)s * max_pages, h_block_table.data() + (size_t)h.seq_slot[s] * max_pages, (size_t)np * 4);
  }
  p += (size_t)S * max_pages;
  d_bt = d_tab + o_bt;
  CK(cudaMemcpyAsync(d_tab, h_tab, (size_t)(p - h_tab) * 4, cudaMemcpyHostToDevice, st));
  n_img = 0;
  for (const EmbRun& e : h.emb) n_img += e.n;
  if (n_img) {
    if (n_img > T) DIE("inkling: %d image rows in a step of %d rows", n_img, T);
    if (!h_img) {  // sized for a whole step of image rows
      CK(cudaMallocHost(&h_img, (size_t)max_rows * D * 2));
      CK(cudaMallocHost(&h_imgrow, (size_t)max_rows * 4));
      d_img = dalloc<bf16>((size_t)max_rows * D);
      d_imgrow = dalloc<int>(max_rows);
    }
    int k = 0;
    for (const EmbRun& e : h.emb) {
      if (e.row < 0 || e.row + e.n > T) DIE("inkling: image run rows %d+%d outside the step (%d rows)", e.row, e.n, T);
      memcpy(h_img + (size_t)k * D, e.src, (size_t)e.n * D * 2);
      for (int i = 0; i < e.n; i++) h_imgrow[k + i] = e.row + i;
      k += e.n;
    }
    CK(cudaMemcpyAsync(d_img, h_img, (size_t)n_img * D * 2, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_imgrow, h_imgrow, (size_t)n_img * 4, cudaMemcpyHostToDevice, st));
  }
  d_tok = d_tab + o_tok; d_rseq = d_tab + o_rseq; d_rpos = d_tab + o_rpos; d_sslot = d_tab + o_slot;
  d_srow0 = d_tab + o_row0; d_tiles = d_tab + o_tiles; d_srows = d_tab + o_srows; d_lrows = d_tab + o_l;
}

inkk::KvMap InkModel::kvmap(bool global) const {
  inkk::KvMap km;
  if (global) { km.bt = d_bt; km.mp = max_pages; }
  else { km.cap = ring_cap; km.thr = d_thr; km.srow0 = d_srow0; km.scr0 = (size_t)max_slots * ring_cap; }
  return km;
}

void InkModel::lin(const bf16* A, const bf16* W, bf16* C, int M, int N, int K) {
  static const int skmax = env_int("INK_SKINNY_MAX", 64);
  if (M <= skmax) inkk::skinny(A, W, C, false, N, M, N, K, st);
  else gemm_bf16(A, W, C, M, N, K, st);
}

void InkModel::lin8(const bf16* A, const bf16* W, const uint8_t* q, const float* s, int row0, bf16* C, int M, int N,
                     int K) {
  static const int w8sk = env_int("INK_W8_SKINNY", 1);
  if (q && M <= inkk::W8_MAX) inkk::w8_gemv(A, K, q + (size_t)row0 * K, s + row0, C, false, N, M, N, K, st);
  else if (q && M <= W8SK_MAX && w8sk) inkk::skinny8(A, q + (size_t)row0 * K, s + row0, C, false, N, M, N, K, st);
  else lin(A, W + (size_t)row0 * K, C, M, N, K);
}

void InkModel::row_kernel(bool conv, const void* X, bool xf32, const float* stk, const float* cw, const float* base,
                          int app, float* Pb, float* copy_to, int nb, const float* Qw, int nq, float* O,
                          const bf16* const* gam, int nnorm, bf16* const* Y, float* Yf) {
  inkk::RowArgs a;
  a.conv = conv ? 1 : 0;
  a.upd = conv && fuse_st ? 1 : 0;
  a.X = X;
  a.xf32 = xf32 ? 1 : 0;
  a.st = stk;
  a.cw = cw;
  a.base = base;
  a.app = app;
  a.P = Pb;
  a.copy_to = copy_to;
  a.blocks = blocks;
  a.nb = nb;
  a.bstride = (long)TDf();
  a.Qw = Qw;
  a.nq = nq;
  a.O = O;
  a.ostride = (long)TDf();
  for (int i = 0; i < nnorm; i++) { a.gam[i] = gam[i]; a.Y[i] = Y[i]; }
  a.nnorm = nnorm;
  a.Yf = Yf;
  inkk::row(a, inkk::Step{d_rseq, d_rpos, d_sslot, d_srow0}, T, st);
  static const int rlog = env_int("INK_ROW_LOG", 0);  // profiling: DRAM byte model of each k_row launch (stderr)
  if (rlog) {
    static long cnt = 0;
    if (cnt++ < rlog) {
      double b = 0;  // per row, in units of D bytes
      if (conv) b += (xf32 ? 4 : 2) + (base ? 4 : 0) + 4; else b += 4;
      if (copy_to) b += 4;
      const int nout = nq ? nq : 1;
      if (nq) b += 4 * nb;
      if (O) b += 4 * nout;
      b += 2 * nnorm + (Yf ? 4 : 0);
      fprintf(stderr, "rowlog %ld T %d conv %d xf32 %d base %d copy %d nb %d nq %d O %d nn %d Yf %d MB %.1f\n", cnt, T, (int)conv,
              (int)xf32, base ? 1 : 0, copy_to ? 1 : 0, nb, nq, O ? 1 : 0, nnorm, Yf ? 1 : 0, b * D * T / 1e6);
    }
  }
}

void InkModel::conv_state(const void* X, bool xf32, int ld, float* stk, int C, int app) {
  if (fuse_st) return;  // done by the row kernel / kv_conv that read this state
  float* tape = !spec_on ? nullptr : stk == st_k ? tp_k : stk == st_v ? tp_v : stk == st_a ? tp_a : tp_m;
  inkk::conv_state(X, xf32, ld, stk, C, app, inkk::Step{d_rseq, d_rpos, d_sslot, d_srow0}, S, d_sspec, tape, st);
}

// the pending post-MLP conv of the previous layer, applied alone: hbuf = resid + conv(ymoe)
void InkModel::settle() {
  if (!pend.on) return;
  row_kernel(true, ymoe, true, st_m, pend.cw, resid, pend.app, hbuf, nullptr, 0, nullptr, 0, nullptr, nullptr, 0,
             nullptr, nullptr);
  conv_state(ymoe, true, D, st_m, D, pend.app);
  pend.on = false;
}


void InkModel::attention(const InkLayer& y, int app) {
  const inkk::Step s{d_rseq, d_rpos, d_sslot, d_srow0};
  const int window = y.global ? 0 : WIN;
  const inkk::KvMap km = kvmap(y.global);
  const bf16* Gq = G;
  const int ldg = cur_ldq;
  if (att_mma) inkk::attn_mma(qf, rs, y.projT, Gq, ldg, kc[app], vc[app], km, kv8, window, ob, d_tiles, n_tiles, s,
                              tiles_small, st, vpart, y.global ? vs_glob : vs_slide);
  else inkk::attn_tile(qf, rs, y.projT, Gq, ldg, (const bf16*)kc[app], (const bf16*)vc[app], km, window, ob, d_tiles,
                       n_tiles, s, st);
  if (n_srows) {
    static const int base_chunk = env_int("INK_SPLIT", 128);
    inkk::attn_split(qf, rs, y.projT, Gq, ldg, kc[app], vc[app], km, kv8, window, ob, apart, d_srows, n_srows,
                     base_chunk, y.global ? ns_glob : ns_slide, s, st);
  }
}

void InkModel::moe(const InkLayer& y) {
  const int R = T * TOPK;
  inkk::router(xmf, y.router, rlog, T, hl_a, hl_o, st);
  inkk::topk(rlog, y.rbias, idx, wt, T, st);
  const int avg = R / NE;
  // decode-sized steps: the CUDA-core grouped GEMV (PM pairs per tile); else the tensor-core tile GEMM
  static const int gv_max = env_int("INK_GEMV_MAX", 16);
  const bool gv = T <= gv_max;
  const int PM = T <= 1 ? 1 : T <= 4 ? 2 : T <= 16 ? 4 : 8;
  static const int big_min = env_int("INK_MOE_BIG", 32);  // avg pairs per expert from which the 128-token tile runs
  const bool big = !gv && avg >= big_min;
  const int NB = avg <= 8 ? 1 : avg <= 16 ? 2 : avg <= 32 ? 4 : 8, TM = gv ? PM : big ? 128 : 8 * NB;
  const int maxtiles = (T <= TM ? 0 : R / TM) + std::min(R, NE);
  inkk::moe_sort(idx, R, TM, offs, perm, inv, mtiles, mntiles, st);
  inkk::MoeGemm a;
  a.tiles = mtiles;
  a.ntiles = mntiles;
  static const int dbg = env_int("INK_DBG_DQ", 0);
  a.dbg = dbg;
  a.W = y.w13.w; a.S = y.w13.s; a.gs = y.w13.gs; a.w_stride = y.w13.w_stride; a.s_stride = y.w13.s_stride;
  a.N = y.w13.N; a.K = y.w13.K; a.fp4 = y.w13.fp4;
  a.X = xm; a.ldx = D; a.rowmap = perm; a.rowdiv = TOPK; a.Y = gu;
  if (big) {
    a.Y = hh;
    inkk::moe_gemm2(a, true, maxtiles, st);
  } else {
    if (gv) {
      a.Y = hh;
      a.swi = 1;
      inkk::moe_gemv(a, PM, maxtiles, st);
      a.swi = 0;
    } else {
      inkk::moe_gemm(a, NB, maxtiles, st);
      inkk::swiglu(gu, hh, R, st);
    }
  }
  a.W = y.w2.w; a.S = y.w2.s; a.gs = y.w2.gs; a.w_stride = y.w2.w_stride; a.s_stride = y.w2.s_stride;
  a.N = y.w2.N; a.K = y.w2.K; a.fp4 = y.w2.fp4;
  a.X = hh; a.ldx = INTER; a.rowmap = nullptr; a.rowdiv = 1; a.Y = ye;
  if (big) inkk::moe_gemm2(a, false, maxtiles, st);
  else if (gv) inkk::moe_gemv(a, PM, maxtiles, st);
  else inkk::moe_gemm(a, NB, maxtiles, st);
  inkk::combine(ye, wt, inv, ymoe, T, st);
}

void InkModel::moe_fast(const InkLayer& y) {
  if (!y.w13_sf) { moe(y); return; }
  const int R = T * TOPK;
  inkk::router(xmf, y.router, rlog, T, hl_a, hl_o, st);
  inkk::topk(rlog, y.rbias, idx, wt, T, st);
  inkk::moe_sort(idx, R, 64, offs, perm, inv, mtiles, mntiles, st);
  MoeGemmArgs g;
  g.E = NE;
  g.cnt = a4cnt;
  g.offs = offs;
  g.A = a4q;
  g.SFA = a4sf;
  // gate / up
  inkk::fast_prep(xm, (size_t)T * D, a4amax, offs, y.w13.gs, D, a4sfoff, a4cnt, a4alpha, a4gin, st);
  inkk::fast_quant(xm, D, perm, TOPK, idx, perm, offs, a4sfoff, a4gin, R, D, a4q, a4sf, st);
  g.N = y.w13.N; g.K = y.w13.K; g.sfoff = a4sfoff; g.W = y.w13.w; g.SFW = y.w13_sf;
  g.w_stride = y.w13.w_stride; g.sfw_stride = y.w13_sfs; g.alpha = a4alpha; g.D = gu;
  gemm_fp4_grouped(g, st);
  // down activation. INK_SWQ: 0 (default) = swiglu, amax, quant (three passes over hh); 1 (opt-in) = swiglu + amax
  // fused, then quant (the same bits as 0); 2 = swiglu straight into the W4A4 activation with the fixed amax
  // CAP_G x CAP_U (hh never stored; fast numerics change, wider KL tail, no faster)
  static const int swq = env_int("INK_SWQ", 0);
  if (swq == 2) {
    inkk::fast_setup(nullptr, a4amax + 1, CAP_G * CAP_U, offs, y.w2.gs, INTER, a4sfoff + NE, a4cnt, a4alpha + NE, a4gin + 1, st);
    inkk::swiglu_q(gu, idx, perm, offs, a4sfoff + NE, a4gin + 1, R, a4q, a4sf, st);
  } else {
    if (swq == 1) {
      inkk::swiglu_amax(gu, hh, R, a4amax + 1, st);
      inkk::fast_setup(a4amax + 1, a4amax + 1, 0.f, offs, y.w2.gs, INTER, a4sfoff + NE, a4cnt, a4alpha + NE, a4gin + 1, st);
    } else {
      inkk::swiglu(gu, hh, R, st);
      inkk::fast_prep(hh, (size_t)R * INTER, a4amax + 1, offs, y.w2.gs, INTER, a4sfoff + NE, a4cnt, a4alpha + NE, a4gin + 1, st);
    }
    inkk::fast_quant(hh, INTER, nullptr, 1, idx, perm, offs, a4sfoff + NE, a4gin + 1, R, INTER, a4q, a4sf, st);
  }
  g.N = y.w2.N; g.K = y.w2.K; g.sfoff = a4sfoff + NE; g.W = y.w2.w; g.SFW = y.w2_sf;
  g.w_stride = y.w2.w_stride; g.sfw_stride = y.w2_sfs; g.alpha = a4alpha + NE; g.D = ye;
  gemm_fp4_grouped(g, st);
  inkk::combine(ye, wt, inv, ymoe, T, st);
}

void InkModel::layer(int l, int pass) {
  launch_check("ink layer");  // INK_CHECK_LAUNCH: the previous layer's launches (gemm.h)
  const InkLayer& y = L[l];
  const int app = app_of(l, pass);
  const bool msgs = y.loop && pass > 1, boundary = l % BLK == 0;
  const size_t TD = TDf();
  const int nb_before = boundary ? l / BLK : l / BLK + 1;
  const int nq = l == 0 ? 0 : (y.global ? 3 : 1);
  float* copy_to = boundary ? blocks + (size_t)(l / BLK) * TD : nullptr;
  // L1: [previous layer's post-MLP conv ->] h, block copy, attention-residual inputs (+ norms)
  {
    const bf16* gam[3] = {y.norm_q, y.norm_k, y.norm_v};
    bf16* Y[3] = {xq, xk, xv};
    const int nn = msgs ? 0 : (y.global ? 3 : 1);
    row_kernel(pend.on, ymoe, true, st_m, pend.cw, resid, pend.app, hbuf, copy_to, nb_before, y.attn_q, nq,
               msgs ? aout : nullptr, gam, nn, Y, nullptr);
    if (pend.on) conv_state(ymoe, true, D, st_m, D, pend.app);
    pend.on = false;
  }
  if (spec_on) {  // drafter taps: the residual entering visits 5, 23, 41
    static const int tv[3] = {5, 23, 41};
    for (int j = 0; j < 3; j++)
      if (tv[j] == visit_of(l, pass)) inkk::tap(hbuf, true, taps, j, T, st);
  }
  if (msgs) {
    // messages from the previous pass: attnres over [prev_blk] + prev_h with this layer's 4 queries
    float* save = blocks;
    blocks = prev_blk;
    row_kernel(false, nullptr, false, nullptr, nullptr, nullptr, 0, prev_h, nullptr, 1,
               msgq + (size_t)(l - LOOP0) * 4 * D, 4, msg, nullptr, 0, nullptr, nullptr);
    blocks = save;
    const InkGate* g3[3] = {&y.gq, &y.gk, &y.gv};
    const bf16* gam[3] = {y.norm_q, y.norm_k, y.norm_v};
    bf16* Y[3] = {xq, xk, xv};
    inkk::GateSet gs;
    for (int k = 0; k < 3; k++) {
      gs.Hs[k] = y.global ? aout + k * TD : aout; gs.M[k] = msg + k * TD;
      gs.Wd[k] = g3[k]->down; gs.Wf[k] = g3[k]->forget; gs.Wg[k] = g3[k]->gain;
      gs.O[k] = gated + k * TD; gs.gam[k] = gam[k]; gs.Y[k] = Y[k];
    }
    gs.dd = dd; gs.ssq = ssqp; gs.hl_a = hl_a; gs.hl_o = hl_o; gs.hl_o2 = hl_o2;
    inkk::gates(gs, 3, T, st);
  }
  // projections
  const bool shared = !y.global && !msgs;
  const bf16 *Gk_, *Gv_;
  int ldk;
  if (shared) {
    cur_ldq = NQ + 2 * y.nk;
    lin8(xq, y.Wqkv, y.Wqkv8, y.sqkv, 0, G, T, cur_ldq, D);
    Gk_ = G + NQ;
    Gv_ = G + NQ + y.nk;
    ldk = cur_ldq;
  } else {
    cur_ldq = NQ;
    static const int skmax = env_int("INK_SKINNY_MAX", 64), lin3 = env_int("INK_LIN3", 1);
    if (y.Wqkv8 && T <= W8SK_MAX) {
      lin8(xq, y.Wqkv, y.Wqkv8, y.sqkv, 0, G, T, NQ, D);
      lin8(xk, y.Wqkv, y.Wqkv8, y.sqkv, NQ, Gk, T, y.nk, D);
      lin8(xv, y.Wqkv, y.Wqkv8, y.sqkv, NQ + y.nk, Gv, T, y.nk, D);
    } else if (T <= skmax && lin3) {  // the three projections in one launch (same bits as three)
      const bf16* xs[3] = {xq, xk, xv};
      const bf16* Ws[3] = {y.Wqkv, y.Wqkv + (size_t)NQ * D, y.Wqkv + (size_t)(NQ + y.nk) * D};
      bf16* ys[3] = {G, Gk, Gv};
      const int Ns[3] = {NQ, y.nk, y.nk};
      inkk::skinny_n(xs, Ws, ys, Ns, 3, T, D, st);
    } else {
      lin(xq, y.Wqkv, G, T, NQ, D);
      lin(xk, y.Wqkv + (size_t)NQ * D, Gk, T, y.nk, D);
      lin(xv, y.Wqkv + (size_t)(NQ + y.nk) * D, Gv, T, y.nk, D);
    }
    Gk_ = Gk;
    Gv_ = Gv;
    ldk = y.nk;
  }
  const inkk::Step s{d_rseq, d_rpos, d_sslot, d_srow0};
  inkk::qprep(G, cur_ldq, y.qscale, y.rscale, qf, rs, y.global, s, T, st);
  const inkk::KvMap km = kvmap(y.global);
  inkk::kv_conv(Gk_, ldk, y.global, st_k, y.kconv, kc[app], km, kv8, true, app, s, T, fuse_st, st);
  inkk::kv_conv(Gv_, ldk, y.global, st_v, y.vconv, vc[app], km, kv8, false, app, s, T, fuse_st, st);
  conv_state(Gk_, false, ldk, st_k, KVC, app);
  conv_state(Gv_, false, ldk, st_v, KVC, app);
  attention(y, app);
  if (any_long && !y.global) {
    inkk::ring_store(kc[app], km, s, T, (int)(KVC * kv_esz()), st);
    inkk::ring_store(vc[app], km, s, T, (int)(KVC * kv_esz()), st);
  }
  lin8(ob, y.Wo, y.Wo8, y.so, 0, op, T, D, QC);
  // post-attention conv + MLP attention residual (+ post norm)
  {
    const bf16* gam[1] = {y.post_norm};
    bf16* Y[1] = {xm};
    row_kernel(true, op, false, st_a, y.aconv, boundary ? nullptr : hbuf, app, resid, nullptr, l / BLK + 1, y.mlp_q, 1,
               msgs ? mlp_in : nullptr, gam, msgs ? 0 : 1, Y, msgs ? nullptr : xmf);
    conv_state(op, false, D, st_a, D, app);
  }
  if (msgs) {
    inkk::GateSet gs;
    gs.Hs[0] = mlp_in; gs.M[0] = msg + 3 * TD; gs.Wd[0] = y.gm.down; gs.Wf[0] = y.gm.forget; gs.Wg[0] = y.gm.gain;
    gs.O[0] = gated; gs.gam[0] = y.post_norm; gs.Y[0] = xm; gs.Yf[0] = xmf;
    gs.dd = dd; gs.ssq = ssqp; gs.hl_a = hl_a; gs.hl_o = hl_o; gs.hl_o2 = hl_o2;
    inkk::gates(gs, 1, T, st);
  }
  // fast: W4A4 experts for prefill-sized steps only (at decode sizes the CUTLASS grouped tiles are slower than the
  // exact GEMV, which reads the same bytes)
  // ... and from INK_FAST_VMIN (9) rows on steps with verify blocks: at 9..64 rows the exact GEMV / tile GEMM read the
  // same expert bytes much more slowly (8 drafted streams at 16k: depth 3 126 -> 104 ms per cycle, depth 1 88 -> 75)
  static const int fast_min = env_int("INK_FAST_MIN", 65), fast_vmin = env_int("INK_FAST_VMIN", 9);
  if (fast && (T >= fast_min || (step_spec && T >= fast_vmin))) moe_fast(y);
  else moe(y);
  pend.on = true;
  pend.app = app;
  pend.cw = y.mconv;
}

void InkModel::head(const std::vector<int>& lrows) {
  const int nl = (int)lrows.size();
  if (!nl) return;
  inkk::gather_rows(fin, d_lrows, nl, D, fin_rows, st);
  if (unembed8 && nl <= inkk::W8_MAX) inkk::w8_gemv(fin_rows, D, unembed8, su8, logits, true, VPAD, nl, VPAD, D, st);
  else if (unembed8 && nl <= W8SK_MAX) inkk::skinny8(fin_rows, unembed8, su8, logits, true, VPAD, nl, VPAD, D, st);
  else if (nl <= 64) inkk::skinny(fin_rows, unembed, logits, true, VPAD, nl, VPAD, D, st);
  else gemm_bf16_f32(fin_rows, unembed, logits, nl, VPAD, D, st);
  inkk::softcap(logits, VPAD, VU, nl, FINAL_CAP, st);
  inkk::argmax(logits, VPAD, VU, nl, d_argmax, st);
}

int InkModel::forward(const StepHost& h) {
  set_step(h);
  // CUDA graphs (INK_GRAPH=1) for decode-shaped steps: every sequence one row, <= 64 rows. The graph's shape depends
  // only on (rows, sequences, split-K chunking, logit rows); the step tables live at fixed offsets and are uploaded
  // before the launch. A key is captured the second time it is seen (the first run allocates lazily).
  static const bool use_graph = env_int("INK_GRAPH", 0) != 0;
  // Shapes: (rows, sequences, logit rows, split depths); which rows are verify rows, positions, slots and pending
  // commits are data in the step tables.
  bool decode_shape = use_graph && T <= 64 && !any_long && n_img == 0;  // image rows: never in a graph
  if (decode_shape) {
    const long key = ((((((((((long)T * 128 + S) * 128 + (long)h.logit_rows.size()) * 128 + ns_glob) * 128 + ns_slide) * 2 +
                     (fuse_st ? 1 : 0)) * 128 + n_tiles) * 2 + (tiles_small ? 1 : 0)) * 64 + vs_glob) * 64 + vs_slide) * 2 + (step_spec ? 1 : 0);
    auto it = graphs.find(key);
    if (it != graphs.end() && it->second) {
      CK(cudaGraphLaunch(it->second, st));
    } else if (it != graphs.end()) {
      cudaGraph_t g;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      body(h);
      CK(cudaStreamEndCapture(st, &g));
      cudaGraphExec_t ge;
      CK(cudaGraphInstantiate(&ge, g, 0));
      CK(cudaGraphDestroy(g));
      it->second = ge;
      CK(cudaGraphLaunch(ge, st));
    } else {
      graphs[key] = nullptr;
      body(h);
    }
  } else {
    body(h);
  }
  const int nl = (int)h.logit_rows.size();
  if (nl) CK(cudaMemcpyAsync(h_argmax.data(), d_argmax, nl * 4, cudaMemcpyDeviceToHost, st));
  launch_check("ink forward end");
  CK(cudaStreamSynchronize(st));
  CK(cudaGetLastError());
  return nl;
}

void InkModel::body(const StepHost& h) {
  const size_t TD = TDf();
  if (spec_on) {  // the accepted rows of each sequence's last verify block enter the conv states
    inkk::conv_commit(st_k, tp_k, KVC, d_sslot, d_snpend, S, st);
    inkk::conv_commit(st_v, tp_v, KVC, d_sslot, d_snpend, S, st);
    inkk::conv_commit(st_a, tp_a, D, d_sslot, d_snpend, S, st);
    inkk::conv_commit(st_m, tp_m, D, d_sslot, d_snpend, S, st);
  }
  inkk::embed(d_tok, embed, embed_norm, hbuf, T, st);
  inkk::emb_rows(d_img, d_imgrow, n_img, hbuf, st);
  pend.on = false;
  for (int l = 0; l < LOOP0; l++) layer(l, 1);
  settle();
  inkk::copyf(hbuf, pre_h, (size_t)T * D, st);
  for (int p = 1; p <= PASSES; p++) {
    if (p > 1) {
      settle();
      inkk::copyf(blocks + (size_t)(LOOP0 / BLK + 1) * TD, prev_blk, (size_t)T * D, st);
      inkk::copyf(hbuf, prev_h, (size_t)T * D, st);
      inkk::copyf(pre_h, hbuf, (size_t)T * D, st);
    }
    for (int l = LOOP0; l < LOOP1; l++) layer(l, p);
  }
  for (int l = LOOP1; l < NL; l++) layer(l, 1);
  {  // final: h = resid + conv(ymoe); attnres over the 4 blocks + h; final norm -> bf16
    const bf16* gam[1] = {final_norm};
    bf16* Y[1] = {fin};
    row_kernel(pend.on, ymoe, true, st_m, pend.cw, resid, pend.app, hbuf, nullptr, NL / BLK, final_q, 1, nullptr, gam,
               1, Y, nullptr);
    if (pend.on) conv_state(ymoe, true, D, st_m, D, pend.app);
    pend.on = false;
  }
  if (spec_on) inkk::tap(fin, false, taps, 3, T, st);
  head(h.logit_rows);
}

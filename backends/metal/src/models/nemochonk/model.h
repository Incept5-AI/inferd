// Mistral NemoChonk (Mistral 5 Nano: mistralai/NemoChonk-Nano-95B-A7B-Preview, Mistral consolidated format) in
// inferd: the model (lane nemochonk, 17 Dec 2026). Text only, correctness first: simple fp32 kernels
// (kernels/model/nemochonk.metal), MLX's NAX bf16 GEMM for the bf16 linears of steps over 8 rows, MLX's mxfp4
// gathered GEMV for the routed experts (the checkpoint's own MXFP4 bytes and E8M0 scales, read natively).
//
// References: vLLM PR #75326 (vllm/models/mistral/mistral_large5/nvidia, Mistral's own implementation) and llama.cpp
// PR #35028 (src/models/nemochonk.cpp). Exact by default: the checkpoint's bf16 weights (the "FP8" linears are stored
// as bf16 with 1x32 block scales; the reference serving path re-quantises them and their activations to FP8 /
// MXFP8, which we do not), fp32 residual streams, GDP states, convolutions, router and softmax.
//
// Architecture (params.json): 72 pattern characters ("M-M-M*EMEM...") = 40 blocks, each a mixer (M = GDP, * = sparse
// MQA attention) plus an optional FFN (- = dense, E = latent MoE); checkpoint tensors keep the character index.
//   Wide residual: 3 f32 streams; a read = RMSnorm(sum_s sigmoid(r_s) S_s) x w; a write S_s = S_s (1 - 0.1
//   sigmoid(-k_s)) + 2 sigmoid(w_s) u. Embedding repeated into the 3 streams; the head reads with its own readout.
//   GDP: gated delta rule with NH = 3 Householder steps per token (decay on the first, q read after the last), 24
//   heads, dk 128, dv 64, short conv 4 + SiLU over q|k|v, L2-normed q / k, then a Mamba2 gated RMS norm per head.
//   Attention: 16 query heads, 1 KV head x 256, NoPE, scale 1/16. DSA top-2048: dense attention up to 2,048 keys
//   (identical to sparse there); past that the lightning indexer (LayerNorm'd q 4 x 128, LayerNorm'd k 128, score
//   sum_h w_h relu(q_h . k) with w = weights_proj x 1/sqrt(128 x 4)) picks each row's top-2048 keys. The reference
//   serves the indexer and the KV cache in FP8; we keep them f32 / bf16.
//   MoE: router (fp32) on a "shortcut" read taken at block start, sigmoid scores, top-10 by score + bias, weights
//   renormalised x 3.16; latent 3072 -> 768, 512 MXFP4 experts 768 -> 4096 -> 768 (tanh-clamped relu^2, clamp 16),
//   RMS norm of the latent sum, 768 -> 3072; shared expert (3072 -> 4096 -> 3072) on the post-mixer FFN read; one
//   write of routed + shared.
// Caches: per slot, per GDP layer a conv state [3][16896] f32 and a state [24][64][128] f32; per attention layer K
// and V [max_ctx][256] bf16. A step runs ONE sequence (slot) of T rows (prefill chunk or decode).
#pragma once
#include <algorithm>
#include <cmath>
#include <random>
#include <cstdio>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include "../../core/config.h"  // the knob registry (NC_*: knob::, as knob_lint requires)
#include <unistd.h>
#include <vector>
#include "../../backend/metal/gpu.h"
#include "../../core/json.h"
#include "../../ops/linear.h"  // MlxGemmParams
#include "args.h"

namespace nc {

inline float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
inline float sigm(float x) { return 1.f / (1.f + std::exp(-x)); }

// Mistral consolidated safetensors: consolidated.safetensors.index.json + shards (or one consolidated.safetensors).
struct Tensors {
  struct T { std::string file, dtype; std::vector<int64_t> shape; size_t off = 0, nbytes = 0; };
  std::map<std::string, T> t;
  std::map<std::string, int> fds;
  std::string dir;
  explicit Tensors(const std::string& d) : dir(d) {
    std::vector<std::string> files;
    std::ifstream ix(d + "/consolidated.safetensors.index.json");
    if (ix) {
      std::stringstream ss; ss << ix.rdbuf();
      json::Value v = json::parse(ss.str());
      std::map<std::string, int> seen;
      for (auto& [k, f] : v["weight_map"].o) if (!seen[f.s]++) files.push_back(f.s);
    } else files.push_back("consolidated.safetensors");
    for (auto& f : files) {
      const int fd = open((d + "/" + f).c_str(), O_RDONLY);
      if (fd < 0) { fprintf(stderr, "nemochonk: cannot open %s/%s\n", d.c_str(), f.c_str()); exit(1); }
      fds[f] = fd;
      uint64_t n = 0;
      if (pread(fd, &n, 8, 0) != 8) { fprintf(stderr, "nemochonk: short read %s\n", f.c_str()); exit(1); }
      std::string h(n, '\0');
      if (pread(fd, h.data(), n, 8) != (ssize_t)n) { fprintf(stderr, "nemochonk: short header %s\n", f.c_str()); exit(1); }
      json::Value hv = json::parse(h);
      for (auto& [k, e] : hv.o) {
        if (k == "__metadata__") continue;
        T x;
        x.file = f;
        x.dtype = e["dtype"].s;
        for (auto& s : e["shape"].a) x.shape.push_back((int64_t)s.n);
        x.off = 8 + n + (size_t)e["data_offsets"][0].n;
        x.nbytes = (size_t)e["data_offsets"][1].n - (size_t)e["data_offsets"][0].n;
        t[k] = x;
      }
    }
  }
  const T& info(const std::string& k) const {
    auto it = t.find(k);
    if (it == t.end()) { fprintf(stderr, "nemochonk: missing tensor %s\n", k.c_str()); exit(1); }
    return it->second;
  }
  bool has(const std::string& k) const { return t.count(k) > 0; }
  void read(const std::string& k, void* dst) const {
    const T& x = info(k);
    const int fd = fds.at(x.file);
    size_t done = 0;
    while (done < x.nbytes) {
      const ssize_t r = pread(fd, (char*)dst + done, std::min<size_t>(x.nbytes - done, 1 << 30), x.off + done);
      if (r <= 0) { fprintf(stderr, "nemochonk: read failed %s\n", k.c_str()); exit(1); }
      done += r;
    }
  }
  std::vector<float> f32(const std::string& k) const {
    const T& x = info(k);
    std::vector<float> v;
    if (x.dtype == "F32") { v.resize(x.nbytes / 4); read(k, v.data()); }
    else if (x.dtype == "BF16") {
      std::vector<uint16_t> h(x.nbytes / 2);
      read(k, h.data());
      v.resize(h.size());
      for (size_t i = 0; i < h.size(); i++) v[i] = bf2f(h[i]);
    } else { fprintf(stderr, "nemochonk: %s: dtype %s\n", k.c_str(), x.dtype.c_str()); exit(1); }
    return v;
  }
};

struct Config {
  int D = 3072, L = 72, H = 16, Dh = 256, V = 262144, Fd = 12288;
  int gH = 24, dk = 128, dv = 64, NH = 3, conv = 4;
  int E = 512, K = 10, Fe = 4096, Lat = 768;
  float eps = 1e-5f, clamp = 16.f, rscale = 3.16f, max_forget = 0.1f;
  int topk = 2048, ixH = 4;  // DSA indexer heads (dsa.n_heads: Nano 4, Flash 8)
  float glo = 0;              // GDP decay lower bound (gdp.decay.lower_bound: Flash -20; 0 = none)
  bool bias_logit = false;    // moe.router_bias_space: "logit" (Flash) or "score" (Nano)
  std::string pattern;
  struct Block { char mixer, ffn; int mi, fi; };  // ffn 0: none; mi / fi = checkpoint layer index
  std::vector<Block> blocks;
  explicit Config(const json::Value& p) {
    auto gi = [&](const json::Value& o, const char* k, int& v) { if (o.has(k)) v = (int)o[k].n; };
    auto gf = [&](const json::Value& o, const char* k, float& v) { if (o.has(k)) v = (float)o[k].n; };
    gi(p, "dim", D); gi(p, "n_layers", L); gi(p, "n_heads", H); gi(p, "head_dim", Dh); gi(p, "vocab_size", V);
    gi(p, "hidden_dim", Fd); gf(p, "norm_eps", eps); gf(p, "squared_relu_tanh_clamp_scale", clamp);
    const auto& g = p["gdp"];
    gi(g, "n_qk_heads", gH); gi(g, "qk_head_dim", dk); gi(g, "v_head_dim", dv); gi(g, "num_householder", NH);
    gi(g, "conv_kernel_size", conv);
    const auto& m = p["moe"];
    gi(m, "num_experts", E); gi(m, "num_experts_per_tok", K); gi(m, "expert_hidden_dim", Fe);
    gi(m, "expert_latent_dim", Lat); gf(m, "routed_scale", rscale);
    gi(p["dsa"], "topk", topk); gi(p["dsa"], "n_heads", ixH);
    if (p["gdp"]["decay"]["lower_bound"].type != json::Value::Null) glo = (float)p["gdp"]["decay"]["lower_bound"].n;
    bias_logit = m["router_bias_space"].s == "logit";
    gf(p["residual"]["wide_residual"]["retention"], "max_forget", max_forget);
    pattern = p["pattern"].s.empty() ? p["hybrid_layer_pattern"].s : p["pattern"].s;
    auto bad = [&](const char* w) { fprintf(stderr, "nemochonk: unsupported config: %s\n", w); exit(1); };
    if ((int)pattern.size() != L) bad("pattern length != n_layers");
    for (int i = 0; i < L;) {
      Block b{pattern[i], 0, i, -1};
      if (b.mixer != 'M' && b.mixer != '*') bad("pattern: a block must start with M or *");
      // the checkpoint keeps a dense FFN under its own character's index, a MoE FFN under the mixer's (the E
      // characters have no tensors)
      if (i + 1 < L && (pattern[i + 1] == '-' || pattern[i + 1] == 'E')) { b.ffn = pattern[i + 1]; b.fi = b.ffn == 'E' ? i : i + 1; i += 2; }
      else i += 1;
      blocks.push_back(b);
    }
    if (dk != 128 || dv != 64 || NH != 3 || conv != 4 || Dh != 256 || p["n_kv_heads"].n != 1 || K > 16 || E != 512)
      bad("shape (dk 128, dv 64, 3 Householder steps, conv 4, Dh 256, 1 KV head, top-k <= 16, 512 experts)");
    if (m["renorm_strategy"].s != "NORMALIZED_SIGMOID" || (m["router_bias_space"].s != "score" && !bias_logit)) bad("routing");
    if (ixH < 1 || ixH > 16 || glo > 0) bad("indexer heads 1..16, decay lower bound <= 0");
    if (p["nope"].s != "nope") bad("RoPE");
    if (p["ffn_type"].s != "squared_relu") bad("ffn_type");
  }
  int convC() const { return gH * dk + gH * NH * dk + gH * NH * dv; }  // 16896
  int gdpN() const { return convC() + gH * dv + gH * NH + gH; }        // + output gate, beta, decay = 18528
};

struct Model {
  Gpu& g;
  Config cfg;
  int max_tokens, n_slots, max_ctx, max_out, max_seqs;

  struct Conn { float r[3], w[3], k[3]; };  // read sigmoid, 2 sigmoid(write), retention
  // `fast` NC_W8 (KL-gated): an MXFP8 copy (e4m3 values + an e8m0 scale per 32, MLX's mxfp8 layout) of a bf16 linear
  // for steps of <= 8 rows; prefill keeps the bf16 GEMM. 1: the linears that carry the checkpoint's own 1x32 block
  // scales (attention, dense FFN, shared experts, indexer wq_b), quantised with those scales (Mistral's serving
  // format); 2: also every other per-layer linear (GDP projections, latent down / up) with computed power-of-two scales.
  struct Q8 { id<MTLBuffer> w = nil, s = nil; };
  struct Layer {
    Config::Block b;
    Conn ac, fc;  // mixer / ffn connections
    float sr[3];  // shortcut read
    id<MTLBuffer> anorm, fnorm, snorm;
    id<MTLBuffer> Wp, Wo;  // GDP: [q k v gate beta decay] x D, o: D x 1536; attention: [q k v] x D, o: D x 4096
    int np = 0, no_k = 0;
    id<MTLBuffer> convw, alog, dtb, onorm;  // GDP
    id<MTLBuffer> W1, W2;                   // dense FFN or shared expert
    int f1 = 0;
    id<MTLBuffer> gate, rbias, down, up, lnorm;  // MoE
    id<MTLBuffer> e1w, e1s, e2w, e2s;            // experts [E][N][K/2] u8, [E][N][K/32] u8
    int gidx = -1, aidx = -1;                    // index among GDP / attention layers
    id<MTLBuffer> ixqn_w, ixqn_b, ixq, ixkw, ixkn_w, ixkn_b;  // DSA indexer: q LayerNorm, wq_b, [wk; weights_proj], k LayerNorm
    Q8 qWp, qWo, qW1, qW2, qdown, qup, qixq;
    std::vector<std::string> nWp, nWo, nW1, nW2, nixq;  // checkpoint names (for their qscales)
  };
  // MTP drafter (params.json "mtp": 1 layer, depth up to 3, MoE with shortcut, its own DSA): load_mtp. Its attention
  // caches are attention index nA (kc / vc / ixk), its layer `mtp`.
  bool has_mtp = false;
  Layer mtp;
  id<MTLBuffer> mtp_lin, mtp_ne, mtp_nh, mtp_nf, mcat, mres, mh, dlog, mhin;
  // copy rows (indices into `src`, bf16 [.][D]) into mhin, contiguous: the drafter's hidden inputs for a batched pass
  BufRef gather_hidden(id<MTLBuffer> src, const std::vector<int>& rows) {
    memcpy(otab.contents, rows.data(), rows.size() * 4);
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      const int D = cfg.D;
      e.k("nc_gather_rows").buf(0, src).buf(1, otab).buf(2, mhin).args(3, D);
      e.threads(MTLSizeMake(D, rows.size(), 1), MTLSizeMake(256, 1, 1));
      e.end();
      [cb commit];
      [cb waitUntilCompleted];
    }
    return BufRef(mhin);
  }
  id<MTLBuffer> fin_buf() const { return fin; }
  id<MTLBuffer> mh_buf() const { return mh; }
  // speculative verify tapes (enable_spec): per GDP layer the state / conv tail after each verify row
  int tape_rows = 0;
  bool tape_on = false;
  std::vector<id<MTLBuffer>> tapes, tapec;
  // `fast` cache options (each KL-gated separately): NC_KV8=1 int8 K / V + an f32 scale per (slot, position);
  // NC_IXQ=1 bf16 / 2 int8 (+ scale) DSA indexer keys (default 0: f32)
  const bool kv8 = knob::on(KN::NC_KV8);
  const int ixq = knob::i(KN::NC_IXQ);
  std::vector<id<MTLBuffer>> ksc, vsc, ixs;  // scales (KV8 / int8 indexer)
  size_t kv_bytes_per_token() const {
    const int nAc = nA + (has_mtp ? 1 : 0);
    return (size_t)nAc * (2 * (kv8 ? cfg.Dh + 4 : cfg.Dh * 2) + (dsa ? (ixq == 0 ? 512 : ixq == 1 ? 256 : 132) : 0));
  }
  bool dsa = false;  // max_ctx > topk: the indexer runs (its key cache is written on every step)
  std::vector<id<MTLBuffer>> ixk;  // per attention layer: [slot][max_ctx][128] f32
  id<MTLBuffer> ixln, ixqo, ixkwo, ixsc, ixidx, ixcnt;
  std::vector<Layer> Ls;
  id<MTLBuffer> embed, head, fnorm_w;
  float fr[3];
  int nG = 0, nA = 0;
  // caches
  std::vector<id<MTLBuffer>> cst, sst;  // per GDP layer: [slot][3][C] f32, [slot][24][64][128] f32
  std::vector<id<MTLBuffer>> kc, vc;    // per attention layer: [slot][max_ctx][256] bf16
  // scratch
  id<MTLBuffer> S, xn, sc, fn, P, CV, Qn, Kn, Bt, G, O, go, ao, u0, u1, ffh, rl, idx, wt, lat, eh, ye, lat2, lhs, iota,
      fin, logits, toks, dummy, rtab, stab, otab, fout, imap, imgb, xplan, zeros, moffs, mperm, minv, mxs;
  size_t weight_bytes = 0;

  id<MTLBuffer> bufb(size_t n) { return g.alloc(std::max<size_t>(n, 16)); }
  id<MTLBuffer> load(const Tensors& ts, const std::vector<std::string>& names, size_t* rows_out = nullptr) {
    size_t bytes = 0, rows = 0;
    for (auto& n : names) { bytes += ts.info(n).nbytes; rows += ts.info(n).shape[0]; }
    id<MTLBuffer> b = bufb(bytes);
    size_t off = 0;
    for (auto& n : names) { ts.read(n, (char*)b.contents + off); off += ts.info(n).nbytes; }
    weight_bytes += bytes;
    if (rows_out) *rows_out = rows;
    return b;
  }
  id<MTLBuffer> loadf(const Tensors& ts, const std::string& n) {
    auto v = ts.f32(n);
    id<MTLBuffer> b = bufb(v.size() * 4);
    memcpy(b.contents, v.data(), v.size() * 4);
    weight_bytes += v.size() * 4;
    return b;
  }
  Conn conn(const Tensors& ts, const std::string& p, bool write) {
    Conn c{};
    auto r = ts.f32(p + ".reader.read_logit");
    for (int s = 0; s < 3; s++) c.r[s] = sigm(r[s]);
    if (write) {
      auto w = ts.f32(p + ".writer.write_logit");
      auto k = ts.f32(p + ".writer.discount.retention_logit");
      for (int s = 0; s < 3; s++) { c.w[s] = 2.f * sigm(w[s]); c.k[s] = 1.f - cfg.max_forget * sigm(-k[s]); }
    }
    return c;
  }

  Model(Gpu& g, const std::string& dir, const json::Value& params, int max_tokens, int n_slots, int max_ctx, int max_out,
        bool with_mtp = false)
      : g(g), cfg(params), max_tokens(max_tokens), n_slots(n_slots), max_ctx((max_ctx + 31) / 32 * 32), max_out(max_out),
        max_seqs(n_slots) {
    Tensors ts(dir);
    load_all(ts);
    if (with_mtp) load_mtp(ts);
    quant_w8(ts);
    alloc_caches();
    alloc_scratch();
  }

  void load_all(const Tensors& ts) {
    const int D = cfg.D;
    embed = load(ts, {"tok_embeddings.weight"});
    head = load(ts, {"output.weight"});
    fnorm_w = load(ts, {"norm.weight"});
    { auto r = ts.f32("wide_residual_readout.read_logit"); for (int s = 0; s < 3; s++) fr[s] = sigm(r[s]); }
    // experts are the bulk (28 layers x 1.7 GB): read layers on a few threads
    Ls.resize(cfg.blocks.size());
    for (size_t bi = 0; bi < cfg.blocks.size(); bi++) {
      Layer& y = Ls[bi];
      y.b = cfg.blocks[bi];
      const std::string M = "layers." + std::to_string(y.b.mi) + ".";
      y.ac = conn(ts, M + "attention_connection", true);
      y.anorm = load(ts, {M + "attention_norm.weight"});
      if (y.b.mixer == 'M') {
        y.gidx = nG++;
        size_t r = 0;
        y.Wp = load(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight",
                         M + "attention.wo_gate.weight", M + "attention.w_beta.weight", M + "attention.w_decay.weight"}, &r);
        if ((int)r != cfg.gdpN()) { fprintf(stderr, "nemochonk: GDP projection rows %zu != %d\n", r, cfg.gdpN()); exit(1); }
        y.np = (int)r;
        y.Wo = load(ts, {M + "attention.wo.weight"});
        y.no_k = cfg.gH * cfg.dv;
        std::vector<float> cw;
        for (const char* p : {"q", "k", "v"}) { auto v = ts.f32(M + "attention." + p + "_conv1d.weight"); cw.insert(cw.end(), v.begin(), v.end()); }
        if ((int)cw.size() != cfg.convC() * 4) { fprintf(stderr, "nemochonk: conv taps %zu\n", cw.size()); exit(1); }
        y.convw = bufb(cw.size() * 4);
        memcpy(y.convw.contents, cw.data(), cw.size() * 4);
        y.alog = loadf(ts, M + "attention.decay.A_log");
        y.dtb = loadf(ts, M + "attention.decay.dt_bias");
        y.onorm = load(ts, {M + "attention.o_norm.weight"});
      } else {
        y.aidx = nA++;
        size_t r = 0;
        y.Wp = load(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight"}, &r);
        y.np = (int)r;  // 4096 + 256 + 256
        y.Wo = load(ts, {M + "attention.wo.weight"});
        y.no_k = cfg.H * cfg.Dh;
        const std::string I = M + "attention.indexer.";
        y.ixqn_w = load(ts, {I + "q_input_norm.weight"});
        y.ixqn_b = load(ts, {I + "q_input_norm.bias"});
        y.ixq = load(ts, {I + "wq_b.weight"});
        y.ixkw = load(ts, {I + "wk.weight", I + "weights_proj.weight"});
        y.ixkn_w = load(ts, {I + "k_norm.weight"});
        y.ixkn_b = load(ts, {I + "k_norm.bias"});
      }
      if (!y.b.ffn) continue;
      const std::string F = "layers." + std::to_string(y.b.fi) + ".";
      y.fc = conn(ts, F + "ffn_connection", true);
      y.fnorm = load(ts, {F + "ffn_norm.weight"});
      if (y.b.ffn == '-') {
        y.W1 = load(ts, {F + "ffn.ffn.w1.weight"});
        y.W2 = load(ts, {F + "ffn.ffn.w2.weight"});
        y.f1 = (int)ts.info(F + "ffn.ffn.w1.weight").shape[0];
      } else {
        { auto r = ts.f32(F + "shortcut_moe_reader.read_logit"); for (int s = 0; s < 3; s++) y.sr[s] = sigm(r[s]); }
        y.snorm = load(ts, {F + "shortcut_moe_pre_norm.weight"});
        y.gate = load(ts, {F + "gate.weight"});
        y.rbias = loadf(ts, F + "router_biases");
        y.down = load(ts, {F + "routed_expert_down_proj.weight"});
        y.up = load(ts, {F + "routed_expert_up_proj.weight"});
        y.lnorm = load(ts, {F + "routed_expert_norm.weight"});
        y.W1 = load(ts, {F + "shared_experts.w1.weight"});
        y.W2 = load(ts, {F + "shared_experts.w2.weight"});
        y.f1 = (int)ts.info(F + "shared_experts.w1.weight").shape[0];
        auto stack = [&](const char* w, const char* suffix) {
          std::vector<std::string> n;
          for (int e = 0; e < cfg.E; e++) n.push_back(F + "experts." + std::to_string(e) + "." + w + ".weight" + suffix);
          return n;
        };
        const auto& i1 = ts.info(F + "experts.0.w1.weight");
        const auto& i2 = ts.info(F + "experts.0.w2.weight");
        if (i1.dtype != "U8" || i1.shape[0] != cfg.Fe || i1.shape[1] * 2 != cfg.Lat || i2.shape[0] != cfg.Lat || i2.shape[1] * 2 != cfg.Fe) {
          fprintf(stderr, "nemochonk: unexpected expert layout\n");
          exit(1);
        }
        // the 4 stacks on 4 threads (the SanDisk reads at ~3 GB/s per stream)
        std::thread t1([&] { y.e1w = load(ts, stack("w1", "")); });
        std::thread t2([&] { y.e1s = load(ts, stack("w1", "_scale")); });
        std::thread t3([&] { y.e2w = load(ts, stack("w2", "")); });
        std::thread t4([&] { y.e2s = load(ts, stack("w2", "_scale")); });
        t1.join(); t2.join(); t3.join(); t4.join();
      }
      fprintf(stderr, "\rnemochonk: loaded block %zu / %zu (%.1f GiB)", bi + 1, cfg.blocks.size(), weight_bytes / 1073741824.0);
    }
    fprintf(stderr, "\n");
  }

  void alloc_caches() {
    const size_t C = cfg.convC();
    dsa = max_ctx > cfg.topk;
    const int nAc = nA + (has_mtp ? 1 : 0);
    if (dsa)
      for (int i = 0; i < nAc; i++) {
        ixk.push_back(bufb((size_t)n_slots * max_ctx * 128 * (ixq == 0 ? 4 : ixq == 1 ? 2 : 1)));
        ixs.push_back(bufb(ixq == 2 ? (size_t)n_slots * max_ctx * 4 : 16));
      }
    for (int i = 0; i < nG; i++) {
      cst.push_back(bufb((size_t)n_slots * 3 * C * 4));
      sst.push_back(bufb((size_t)n_slots * cfg.gH * cfg.dv * cfg.dk * 4));
    }
    for (int i = 0; i < nAc; i++) {
      kc.push_back(bufb((size_t)n_slots * max_ctx * cfg.Dh * (kv8 ? 1 : 2)));
      vc.push_back(bufb((size_t)n_slots * max_ctx * cfg.Dh * (kv8 ? 1 : 2)));
      ksc.push_back(bufb(kv8 ? (size_t)n_slots * max_ctx * 4 : 16));
      vsc.push_back(bufb(kv8 ? (size_t)n_slots * max_ctx * 4 : 16));
    }
  }
  size_t gdp_slot_bytes() const { return (size_t)3 * cfg.convC() * 4 + (size_t)cfg.gH * cfg.dv * cfg.dk * 4; }
  // NC_GDP_CHUNK (lane pf082m): TC * 10 + RS, the chunked (WY) GDP scan for prefill steps without a tape: TC tokens a
  // chunk (4 / 8), the 64 value rows over RS threadgroups in phase 2 (1 / 2 / 4); 0 = off. A reorder: D16-gated.
  const int gdp_chunk = [] {
    const int v = knob::i(KN::NC_GDP_CHUNK), tc = v / 10, rs = v % 10;
    if (v && !((tc == 4 || tc == 8) && (rs == 1 || rs == 2 || rs == 4))) {
      fprintf(stderr, "nemochonk: NC_GDP_CHUNK=%d: want TC*10+RS with TC 4/8, RS 1/2/4\n", v);
      exit(1);
    }
    return v;
  }();
  id<MTLBuffer> gcU, gcW, gcKd, gcP, gcGe;  // NC_GDP_CHUNK scratch
  void alloc_scratch() {
    const size_t T = max_tokens, D = cfg.D, R = T * cfg.K;
    S = bufb(T * 3 * D * 4);
    xn = bufb(T * D * 2); sc = bufb(T * D * 2); fn = bufb(T * D * 2);
    P = bufb(T * cfg.gdpN() * 2);
    CV = bufb(T * cfg.convC() * 4);
    Qn = bufb(T * cfg.gH * cfg.dk * 4);
    Kn = bufb(T * cfg.gH * cfg.NH * cfg.dk * 4);
    Bt = bufb(T * cfg.gH * cfg.NH * 4);
    G = bufb(T * cfg.gH * 4);
    O = bufb(T * cfg.gH * cfg.dv * 4);
    if (gdp_chunk) {
      const size_t sub = T * cfg.gH * cfg.NH;
      gcU = bufb(sub * cfg.dv * 4); gcW = bufb(sub * cfg.dk * 4); gcKd = bufb(sub * cfg.dk * 4);
      gcP = bufb(T * cfg.gH * ((gdp_chunk / 10) * 3 + 1) * 4); gcGe = bufb(T * cfg.gH * 4);
    }
    go = bufb(T * cfg.gH * cfg.dv * 2);
    ao = bufb(T * cfg.H * cfg.Dh * 2);
    u0 = bufb(T * D * 2); u1 = bufb(T * D * 2);
    ffh = bufb(T * std::max(cfg.Fd, cfg.Fe) * 2);
    rl = bufb(T * cfg.E * 4);
    idx = bufb(R * 4); wt = bufb(R * 4);
    lat = bufb(T * cfg.Lat * 2); lat2 = bufb(T * cfg.Lat * 2);
    eh = bufb(R * cfg.Fe * 2); ye = bufb(R * cfg.Lat * 2);
    lhs = bufb(R * 4); iota = bufb(R * 4);
    for (size_t p = 0; p < R; p++) { ((int*)lhs.contents)[p] = (int)(p / cfg.K); ((int*)iota.contents)[p] = (int)p; }
    fin = bufb(T * D * 2);
    logits = bufb((size_t)max_out * cfg.V * 4);
    toks = bufb(T * 4);
    dummy = bufb(64);
    zeros = bufb(T * 4);  // NC_W8: the "expert" index of every row (0)
    moffs = bufb((cfg.E + 1) * 4); mperm = bufb(R * 4); minv = bufb(R * 4); mxs = bufb(R * cfg.Lat * 2);
    imap = bufb(T * 4); imgb = bufb(T * D * 2);
    xplan = bufb(((T + kChunkRows - 1) / kChunkRows) * xplan_ints(kChunkRows * cfg.K) * 4);
    rtab = bufb(T * 16); stab = bufb((size_t)n_slots * 16); otab = bufb(std::max<size_t>(max_out, T) * 4); fout = bufb(std::max<size_t>(max_out, n_slots) * D * 2);
    if (dsa) {
      ixln = bufb(T * D * 2); ixqo = bufb(T * cfg.ixH * 128 * 2); ixkwo = bufb(T * (128 + cfg.ixH) * 2);
      ixsc = bufb(T * (size_t)max_ctx * 4); ixidx = bufb(T * (size_t)cfg.topk * 4); ixcnt = bufb(T * 4);
    }
  }

  // ---- dispatch helpers
  // C [M][N] = A [M][K] W^T (bf16 W); M <= 8 or f32out: the fixed-order row kernel; else MLX's NAX bf16 GEMM.
  void lin(Enc& e, id<MTLBuffer> A, id<MTLBuffer> W, id<MTLBuffer> C, int M, int N, int K, bool f32out = false, size_t coff = 0,
           const Q8* q = nullptr) {
    if (q && q->w && M <= 8 && !f32out) {  // NC_W8: MXFP8 rows (MLX gather_qmv with one "expert", row i -> x row i)
      const int one = 1, E1 = 1;
      const int xshape[3] = {M, 1, K}, wshape[3] = {E1, N, K}, bshape[1] = {M};
      const int64_t xstr[1] = {K}, wstr[1] = {(int64_t)N * K / 4}, sstr[1] = {(int64_t)N * K / 32}, lstr[1] = {1}, rstr[1] = {1};
      e.k("mxfp8_gather_qmv_bfloat16_t_gs_32_b_8").buf(0, q->w).buf(1, q->s).buf(2, dummy).buf(3, A).buf(4, iota).buf(5, zeros)
          .buf(6, BufRef(C, coff)).args(7, K).args(8, N).args(9, one).args(10, xshape).args(11, xstr).args(12, one).args(13, wshape)
          .args(14, wstr).args(15, sstr).args(16, one).args(17, bshape).args(18, lstr).args(19, rstr);
      e.groups(MTLSizeMake(1, (N + 7) / 8, M), MTLSizeMake(32, 2, 1));
      return;
    }
    // the fixed-order row kernel up to row_max rows (NC_ROW_MAX, default 16: 16 rows on MLX's GEMM ran 20 ms a step
    // against ~9 for one weight read): every row then computes what a one-row decode does (D16: the same f32 sums in
    // another order than the GEMM's; 9-32-row steps change bits, 1-8-row and prefill chunks do not)
    if (M <= 8 || f32out || !g.nax || (M <= row_max && !f32out)) {
      NcMv p{M, N, K, K, N};
      // f32 outputs (router) of any M keep the R = 8 kernels with their f32 store: the 16/32-row kernels store bf16
      const int R = M <= 4 ? 4 : (M <= 8 || f32out || M > row_max) ? 8 : M <= 16 ? 16 : 32;
      if (R > 8) {
        e.k(R == 16 ? "nc_mv16_r16_m0" : "nc_mv16_r32_m0").buf(0, A).buf(1, W).buf(2, BufRef(C, coff)).args(3, p);
        e.groups(MTLSizeMake((M + R - 1) / R, (N + 7) / 8, 1), MTLSizeMake(256, 1, 1));
        return;
      }
      e.k(R == 4 ? (f32out ? "nc_mv16_m2" : "nc_mv16_m0") : (f32out ? "nc_mv16_r8_m2" : "nc_mv16_r8_m0"))
          .buf(0, A).buf(1, W).buf(2, BufRef(C, coff)).args(3, p);
      e.groups(MTLSizeMake((M + R - 1) / R, (N + 7) / 8, 1), MTLSizeMake(256, 1, 1));
      return;
    }
    const bool big = M >= 512;
    const int BM = big ? 128 : 64, BN = 128, BK = big ? 512 : 256;
    MlxGemmParams gp{M, N, K, K, K, N, (N + BN - 1) / BN, (M + BM - 1) / BM, 0, 0, 0, 0, K / BK, 0};
    e.k(g.pso_fc(big ? "mlx_gemm_bf16_nt_bm128_bn128_bk512" : "mlx_gemm_bf16_nt_bm64_bn128_bk256",
                 {{10, false}, {100, false}, {110, false}, {200, M % BM == 0}, {201, N % BN == 0}, {202, K % BK == 0}}))
        .buf(0, A).buf(1, W).buf(3, BufRef(C, coff)).args(4, gp);
    e.groups(MTLSizeMake(gp.tiles_n, gp.tiles_m, 1), MTLSizeMake(big ? 512 : 256, 1, 1));
  }
  // MLX mxfp4 gathered GEMV: y[p] = W[rhs[p]] x[lhs[p]] for B pairs (W [E][N][K] packed, E8M0 scales per 32)
  void gqmv(Enc& e, id<MTLBuffer> x, int ldx, BufRef lhs_, BufRef rhs, id<MTLBuffer> w, id<MTLBuffer> s,
            BufRef y, int B, int N, int K) {
    const int one = 1, bits = 4, gsz = 32;
    const int xshape[3] = {B, 1, K}, wshape[3] = {cfg.E, N, K}, bshape[1] = {B};
    const int64_t xstr[1] = {ldx}, wstr[1] = {(int64_t)N * K * bits / 32}, sstr[1] = {(int64_t)N * K / gsz}, lstr[1] = {1}, rstr[1] = {1};
    e.k("mxfp4_gather_qmv_bfloat16_t_gs_32_b_4").buf(0, w).buf(1, s).buf(2, dummy).buf(3, x).buf(4, lhs_).buf(5, rhs).buf(6, y)
        .args(7, K).args(8, N).args(9, one).args(10, xshape).args(11, xstr).args(12, one).args(13, wshape).args(14, wstr)
        .args(15, sstr).args(16, one).args(17, bshape).args(18, lstr).args(19, rstr);
    e.groups(MTLSizeMake(1, (N + 7) / 8, B), MTLSizeMake(32, 2, 1));
  }
  void read(Enc& e, const float* r, id<MTLBuffer> w, id<MTLBuffer> Y, int T) {
    NcRead a{T, cfg.D, cfg.eps, r[0], r[1], r[2]};
    e.k("nc_read").buf(0, S).buf(1, w).buf(2, Y).args(3, a);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void write(Enc& e, const Conn& c, id<MTLBuffer> U0, id<MTLBuffer> U1, int T) {
    NcWrite a{T, cfg.D, U1 ? 2 : 1, c.w[0], c.w[1], c.w[2], c.k[0], c.k[1], c.k[2]};
    e.k("nc_write").buf(0, S).buf(1, U0).buf(2, U1 ? U1 : U0).args(3, a);
    e.threads(MTLSizeMake(cfg.D, T, 1), MTLSizeMake(256, 1, 1));
  }
  // write + the next reads in one dispatch (NC_FUSE=0: the separate kernels; same bits)
  const bool fuse_wr = knob::on(KN::NC_FUSE);
  void write_read(Enc& e, const Conn& c, id<MTLBuffer> U0, id<MTLBuffer> U1, int T, const float* r1, id<MTLBuffer> w1,
                  id<MTLBuffer> Y1, const float* r2 = nullptr, id<MTLBuffer> w2 = nil, id<MTLBuffer> Y2 = nil) {
    if (!fuse_wr) {
      write(e, c, U0, U1, T);
      read(e, r1, w1, Y1, T);
      if (r2) read(e, r2, w2, Y2, T);
      return;
    }
    NcWR a{T, cfg.D, U1 ? 2 : 1, r2 ? 2 : 1, c.w[0], c.w[1], c.w[2], c.k[0], c.k[1], c.k[2], cfg.eps,
           r1[0], r1[1], r1[2], r2 ? r2[0] : 0.f, r2 ? r2[1] : 0.f, r2 ? r2[2] : 0.f};
    e.k("nc_wread").buf(0, S).buf(1, U0).buf(2, U1 ? U1 : U0).buf(3, w1).buf(4, Y1).buf(5, r2 ? w2 : w1).buf(6, r2 ? Y2 : Y1).args(7, a);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void relu2(Enc& e, id<MTLBuffer> X, int n, int cols, bool rnd) {
    NcAct a{n, cols, cols, cfg.clamp};
    e.k(rnd ? "nc_relu2_r" : "nc_relu2_f").buf(0, X).args(1, a);
    e.threads(MTLSizeMake(cols, n, 1), MTLSizeMake(256, 1, 1));
  }

  // NC_GDP_BLK (lane pf082m): RS * 100 + TB, the blocked same-bits scan for prefill steps (0 = nc_gdp_scan)
  const int gdp_blk = [] {
    const int v = knob::i(KN::NC_GDP_BLK), rs = v / 100, tb = v % 100;
    if (v && !((rs == 1 || rs == 2 || rs == 4 || rs == 8) && tb == 8)) {
      fprintf(stderr, "nemochonk: NC_GDP_BLK=%d: want RS*100+8 with RS 1/2/4/8\n", v);
      exit(1);
    }
    return v;
  }();
  // NC_GDP_STEP: a step's leading sequences of up to kStepRows rows (decoding, or verifying a draft) go through one kernel,
  // same bits; what follows them (prompt chunks) through the staged ones
  const bool gdp_step = knob::on(KN::NC_GDP_STEP);
  static constexpr int kStepRows = 8;
  int short_seqs = 0;  // how many those are; set per step
  void gdp(Enc& e, const Layer& y, int T, int S) {
    const int C = cfg.convC(), N = y.np, H = cfg.gH, Sh = gdp_step ? short_seqs : 0;
    lin(e, xn, y.Wp, P, T, N, cfg.D, false, 0, &y.qWp);
    const NcGdp a{T, H, cfg.dk, cfg.dv, cfg.NH, N, C + H * cfg.dv, C + H * cfg.dv + H * cfg.NH, C, 1.f / std::sqrt((float)cfg.dk), cfg.eps,
                  tape_on ? 1 : 0, cfg.glo};
    if (S > Sh) gdp_staged(e, y, a, S - Sh, BufRef(stab, (size_t)Sh * 16));
    if (Sh) {  // after them: some of the staged kernels run over all rows of the step
      e.k("nc_gdp_step").buf(0, P).buf(1, cst[y.gidx]).buf(2, y.convw).buf(3, y.alog).buf(4, y.dtb).buf(5, sst[y.gidx]).buf(6, y.onorm)
          .buf(7, go).args(8, a).buf(9, stab).buf(10, tape_on ? tapes[y.gidx] : dummy).buf(11, tape_on ? tapec[y.gidx] : dummy);
      e.groups(MTLSizeMake(H, Sh, 1), MTLSizeMake(256, 1, 1));
    }
    lin(e, go, y.Wo, u0, T, cfg.D, H * cfg.dv, false, 0, &y.qWo);
  }
  // P -> go for the S sequences in stab
  void gdp_staged(Enc& e, const Layer& y, const NcGdp& a, int S, BufRef stab) {
    const int T = a.T, C = cfg.convC(), N = y.np, H = cfg.gH;
    NcConv cv{T, C, N};
    e.k("nc_conv").buf(0, P).buf(1, cst[y.gidx]).buf(2, y.convw).buf(3, CV).args(4, cv).buf(5, rtab);
    e.threads(MTLSizeMake(C, T, 1), MTLSizeMake(256, 1, 1));
    if (tape_on) {
      e.k("nc_conv_tape").buf(0, P).buf(1, cst[y.gidx]).buf(2, tapec[y.gidx]).args(3, cv).buf(4, rtab);
      e.threads(MTLSizeMake(C, T, 1), MTLSizeMake(256, 1, 1));
    }
    e.k("nc_conv_state").buf(0, P).buf(1, cst[y.gidx]).args(2, cv).buf(3, stab);
    e.threads(MTLSizeMake(C, S, 1), MTLSizeMake(256, 1, 1));
    e.k("nc_gdp_prep").buf(0, CV).buf(1, P).buf(2, y.alog).buf(3, y.dtb).buf(4, Qn).buf(5, Kn).buf(6, Bt).buf(7, G).args(8, a);
    e.groups(MTLSizeMake(T, H, 1), MTLSizeMake(128, 1, 1));
    if (gdp_chunk && !tape_on && T >= 32 && cfg.NH == 3 && cfg.dk == 128 && cfg.dv == 64) {  // NC_GDP_CHUNK: a reorder
      const int tc = gdp_chunk / 10, rs = gdp_chunk % 10;
      char nm[48];
      snprintf(nm, sizeof nm, "nc_gdpc_prep_%d", tc);
      e.k(nm).buf(0, CV).buf(1, Qn).buf(2, Kn).buf(3, Bt).buf(4, G).args(5, a).buf(6, stab).buf(7, gcU).buf(8, gcW).buf(9, gcKd)
          .buf(10, gcP).buf(11, gcGe);
      e.groups(MTLSizeMake(H, (T + tc - 1) / tc, S), MTLSizeMake(256, 1, 1));
      snprintf(nm, sizeof nm, "nc_gdpc_scan_%d_%d", tc, rs);
      e.k(nm).buf(0, gcU).buf(1, gcW).buf(2, gcKd).buf(3, gcP).buf(4, gcGe).buf(5, Qn).buf(6, sst[y.gidx]).buf(7, O).args(8, a)
          .buf(9, stab);
      e.groups(MTLSizeMake(H, S, rs), MTLSizeMake(64 / rs * 4, 1, 1));
    } else if (gdp_blk && !tape_on && T >= 32 && cfg.NH == 3 && cfg.dk == 128 && cfg.dv == 64) {  // NC_GDP_BLK: same bits
      const int rs = gdp_blk / 100, tb = gdp_blk % 100;
      char nm[48];
      snprintf(nm, sizeof nm, "nc_gdp_scan_blk_%d_%d", rs, tb);
      e.k(nm).buf(0, CV).buf(1, Qn).buf(2, Kn).buf(3, Bt).buf(4, G).buf(5, sst[y.gidx]).buf(6, O).args(7, a).buf(8, stab);
      e.groups(MTLSizeMake(H, S, rs), MTLSizeMake(64 / rs * 4, 1, 1));
    } else {
      e.k("nc_gdp_scan").buf(0, CV).buf(1, Qn).buf(2, Kn).buf(3, Bt).buf(4, G).buf(5, sst[y.gidx]).buf(6, O).args(7, a).buf(8, stab).buf(9, tape_on ? tapes[y.gidx] : dummy);
      e.groups(MTLSizeMake(H, S, 1), MTLSizeMake(256, 1, 1));
    }
    e.k("nc_gdp_out").buf(0, O).buf(1, P).buf(2, y.onorm).buf(3, go).args(4, a);
    e.groups(MTLSizeMake(T, H, 1), MTLSizeMake(cfg.dv, 1, 1));
  }
  // maxn: the most keys a row of the step has (its position + 1)
  void attn(Enc& e, const Layer& y, int T, int maxn) {
    const int N = y.np, Dh = cfg.Dh;
    lin(e, xn, y.Wp, P, T, N, cfg.D, false, 0, &y.qWp);
    id<MTLBuffer> k = kc[y.aidx], v = vc[y.aidx];
    NcKv kv{T, Dh, max_ctx, N, cfg.H * Dh, cfg.H * Dh + Dh};
    id<MTLBuffer> ks = ksc[y.aidx], vs = vsc[y.aidx];
    e.k(kv8 ? "nc_kv_store_q8" : "nc_kv_store").buf(0, P).buf(1, k).buf(2, v).args(3, kv).buf(4, rtab).buf(5, ks).buf(6, vs);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(Dh, 1, 1));
    NcAttn a{T, cfg.H, Dh, max_ctx, N, 1.f / std::sqrt((float)Dh)};
    if (dsa) {  // the indexer's keys for these rows (every step), then the selection when a row has > topk keys
      NcLn ln{T, cfg.D, cfg.D, 1e-6f};
      const int ixr = 128 + cfg.ixH;  // wk (128) + weights_proj (ixH)
      lin(e, xn, y.ixkw, ixkwo, T, ixr, cfg.D);
      NcIx ix{T, cfg.ixH * 128, ixr, max_ctx, 1.f / std::sqrt(128.f) / std::sqrt((float)cfg.ixH), cfg.ixH};
      e.k(ixq == 0 ? "nc_ix_k" : ixq == 1 ? "nc_ix_k_b16" : "nc_ix_k_q8").buf(0, ixkwo).buf(1, y.ixkn_w).buf(2, y.ixkn_b)
          .buf(3, ixk[y.aidx]).args(4, ix).buf(5, rtab).buf(6, ixs[y.aidx]);
      e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(128, 1, 1));
      if (maxn > cfg.topk) {
        e.k("nc_layernorm").buf(0, xn).buf(1, y.ixqn_w).buf(2, y.ixqn_b).buf(3, ixln).args(4, ln);
        e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        lin(e, ixln, y.ixq, ixqo, T, cfg.ixH * 128, cfg.D, false, 0, &y.qixq);
        if (ix_tile && T > 1) {  // NC_IX_TILE: each key read once per 16 rows (same per-(row, key) code)
          e.k(ixq == 0 ? "nc_ix_score_t" : ixq == 1 ? "nc_ix_score_t_b16" : "nc_ix_score_t_q8").buf(0, ixqo).buf(1, ixkwo)
              .buf(2, ixk[y.aidx]).buf(3, ixsc).args(4, ix).buf(5, rtab).buf(6, ixs[y.aidx]);
          e.groups(MTLSizeMake((maxn + 7) / 8, (T + 15) / 16, 1), MTLSizeMake(256, 1, 1));
        } else {
          e.k(ixq == 0 ? "nc_ix_score" : ixq == 1 ? "nc_ix_score_b16" : "nc_ix_score_q8").buf(0, ixqo).buf(1, ixkwo)
              .buf(2, ixk[y.aidx]).buf(3, ixsc).args(4, ix).buf(5, rtab).buf(6, ixs[y.aidx]);
          e.groups(MTLSizeMake((maxn + 7) / 8, T, 1), MTLSizeMake(256, 1, 1));
        }
        NcSel sl{T, cfg.topk, max_ctx};
        e.k(ix_radix ? "nc_ix_topk_radix" : "nc_ix_topk").buf(0, ixsc).buf(1, ixidx).buf(2, ixcnt).args(3, sl).buf(4, rtab);
        e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(1024, 1, 1));
        const int tk = cfg.topk;
        // NC_SEL_HG (pf082m, same bits): HG heads a threadgroup, each selected K / V row loaded once for all of them
        static const int sel_hg = knob::i(KN::NC_SEL_HG);
        const int hg = (sel_hg == 2 || sel_hg == 4 || sel_hg == 8) && cfg.H % sel_hg == 0 ? sel_hg : 1;
        char sn[32];
        if (hg > 1) snprintf(sn, sizeof sn, "nc_attn_sel_hg%d%s", hg, kv8 ? "_q8" : "");
        else snprintf(sn, sizeof sn, "%s", kv8 ? "nc_attn_sel_q8" : "nc_attn_sel");
        e.k(sn).buf(0, P).buf(1, k).buf(2, v).buf(3, ao).args(4, a).buf(5, ixidx).buf(6, ixcnt)
            .args(7, tk).buf(8, rtab).buf(9, ks).buf(10, vs);
        e.groups(MTLSizeMake(T, cfg.H / hg, 1), MTLSizeMake(256, 1, 1));
        lin(e, ao, y.Wo, u0, T, cfg.D, cfg.H * Dh, false, 0, &y.qWo);
        return;
      }
    }
    e.k(kv8 ? "nc_attn_q8" : "nc_attn").buf(0, P).buf(1, k).buf(2, v).buf(3, ao).args(4, a).buf(5, rtab).buf(6, ks).buf(7, vs);
    e.groups(MTLSizeMake(T, cfg.H, 1), MTLSizeMake(256, 1, 1));
    lin(e, ao, y.Wo, u0, T, cfg.D, cfg.H * Dh, false, 0, &y.qWo);
  }
  // Routed experts, grouped (default): each expert's MXFP4 weights read once for every (row, pick) pair that chose
  // it (DeepSeek's ds_xplan_par + ds_xqmv_mxfp4 from kernels/linear/mlx_fpq.metal: per pair the arithmetic of
  // mxfp4_gather_qmv line for line, so the outputs are bit-identical to the per-pair path). Steps of more than 102
  // rows run in chunks of <= 102 rows (1,020 pairs: the parallel planner's limit). NC_MOE_PERPAIR=1: the old path.
  const bool moe_grouped = !knob::present(KN::NC_MOE_PERPAIR);
  static constexpr int kXMR = 8, kChunkRows = 102;
  static size_t xplan_ints(int np) { return 1 + 2 * (size_t)np + (size_t)kXMR * np; }
  void xqmv(Enc& e, BufRef x, id<MTLBuffer> w, id<MTLBuffer> s, BufRef plan, BufRef y, int np, int xdiv, int N, int K, int mr) {
    struct { int K, N, xdiv, maxg; long wstr, sstr; } a{K, N, xdiv, np, (long)N * K * 4 / 32, (long)N * K / 32};
    const char* name = mr == 2 ? "ds_xqmv_mxfp4_m2" : mr == 4 ? "ds_xqmv_mxfp4_m4" : "ds_xqmv_mxfp4";
    e.k(name).buf(0, w).buf(1, s).buf(2, x).buf(3, plan).buf(4, y).args(5, a).buf(6, w).buf(7, s).buf(8, y);
    e.groups(MTLSizeMake(np, (N + 7) / 8, 1), MTLSizeMake(32, 2, 1));
  }
  // rows [0, Tg) grouped, rows [Tg, T) per pair (same bits either way: the per-pair arithmetic is identical). Grouping
  // wins for the decode / verify rows (one read of each expert for all its rows), per pair for prefill chunks (a
  // 512-row chunk: 1,125 tok/s per pair vs 814 grouped, 4k prompt).
  int moe_tg = 0;  // set per step: the rows of the leading sequences with <= kGroupRows rows each
  static constexpr int kGroupRows = 8;
  const int group_max = knob::i(KN::NC_GROUP_MAX);
  const bool ix_radix = knob::on(KN::NC_IX_RADIX);
  const bool ix_tile = knob::on(KN::NC_IX_TILE);  // the indexer scores tiled over 16 rows (same per-(row, key) code)  // the indexer top-k threshold by radix select (same keys)
  const int row_max = knob::i(KN::NC_ROW_MAX);  // 32-row tiles lost (B=32 418 -> 308)
  void experts_grouped(Enc& e, const Layer& y, int T) {
    const int K = cfg.K, Fe = cfg.Fe, Lat = cfg.Lat;
    const int Tg = std::min(T, moe_tg), R = T * K, Rg = Tg * K;
    if (Tg < T) {  // the prefill rows, per pair
      gqmv(e, lat, Lat, BufRef(lhs, (size_t)Rg * 4), BufRef(idx, (size_t)Rg * 4), y.e1w, y.e1s, BufRef(eh, (size_t)Rg * Fe * 2), R - Rg, Fe, Lat);
    }
    T = Tg;
    struct Ch { int r0, n, np, mr; size_t poff; };
    std::vector<Ch> ch;
    size_t poff = 0;
    for (int r0 = 0; r0 < T; r0 += kChunkRows) {
      const int n = std::min(kChunkRows, T - r0), np = n * K;
      ch.push_back({r0, n, np, n <= 2 ? 2 : n <= 4 ? 4 : kXMR, poff});
      poff += xplan_ints(np) * 4;
    }
    for (auto& c : ch) {
      const int maxg = c.np, cap = c.mr;
      if (c.n == 1) {  // one row: the trivial plan (each of its K experts a group of one)
        e.k("nc_plan1").buf(0, BufRef(idx, (size_t)c.r0 * K * 4)).buf(1, BufRef(xplan, c.poff)).args(2, K);
        e.threads(MTLSizeMake(K, 1, 1), MTLSizeMake(32, 1, 1));
      } else {
        e.k("ds_xplan_par").buf(0, BufRef(idx, (size_t)c.r0 * K * 4)).buf(1, BufRef(xplan, c.poff)).args(2, c.np).args(3, maxg).args(4, cap);
        e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
      }
      xqmv(e, BufRef(lat, (size_t)c.r0 * Lat * 2), y.e1w, y.e1s, BufRef(xplan, c.poff), BufRef(eh, (size_t)c.r0 * K * Fe * 2), c.np, K, Fe, Lat, c.mr);
    }
    relu2(e, eh, R, Fe, true);
    for (auto& c : ch)
      xqmv(e, BufRef(eh, (size_t)c.r0 * K * Fe * 2), y.e2w, y.e2s, BufRef(xplan, c.poff), BufRef(ye, (size_t)c.r0 * K * Lat * 2), c.np, 1, Lat, Fe, c.mr);
    if (Tg * K < R)
      gqmv(e, eh, Fe, BufRef(iota, (size_t)Rg * 4), BufRef(idx, (size_t)Rg * 4), y.e2w, y.e2s, BufRef(ye, (size_t)Rg * Lat * 2), R - Rg, Lat, Fe);
  }
  // Steps of >= NC_SORT_MIN rows (default 17: prefill chunks, decode batches of 17+): the pairs sorted by expert and MLX's
  // NAX gather_qmm over the checkpoint's MXFP4 experts (each expert's weights read once per tile of its rows; tensor
  // units). D16: the same f32-accumulated products in another order than the per-pair GEMV (KL-gated, not same bits).
  const int sort_min = knob::i(KN::NC_SORT_MIN);  // 17: B=32 decode at 8k 400 -> 463 tok/s vs 33
  bool sorted_step = false;
  bool mtp_shortcut = true;
  const bool sort_nax = knob::on(KN::NC_SORT_NAX);
  void gather_mm(Enc& e, BufRef A, id<MTLBuffer> w, id<MTLBuffer> s, id<MTLBuffer> C, int R, int N, int K) {
    const int E = cfg.E;
    char name[160];
    if (!sort_nax) {  // MLX's simdgroup-matrix gather_qmm_rhs (16 x 32 x 32 tiles, 1 x 2 simdgroups)
      const int bm = 16;
      snprintf(name, sizeof name, "mxfp4_gather_qmm_rhs_nt_bfloat16_t_gs_32_b_4_bm_16_bn_32_bk_32_wm_1_wn_2");
      e.k(g.pso_fc(name, {{200, false}, {201, N % 32 == 0}, {202, K % 32 == 0}}))
          .buf(0, A).buf(1, w).buf(2, s).buf(3, dummy).buf(4, moffs).buf(5, C).args(6, R).args(7, N).args(8, K).args(9, E);
      e.groups(MTLSizeMake((N + 31) / 32, std::min(R, (R + bm - 1) / bm + E - 1), 1), MTLSizeMake(32, 2, 1));
      return;
    }
    const int bm = R / cfg.E >= 16 ? 64 : 32;
    snprintf(name, sizeof name, "mxfp4_gather_qmm_rhs_nax_nt_bfloat16_t_gs_32_b_4_bm_%d_bn_64_bk_64_wm_2_wn_2", bm);
    e.k(g.pso_fc(name, {{200, false}, {201, N % 64 == 0}, {202, K % 64 == 0}}))
        .buf(0, A).buf(1, w).buf(2, s).buf(3, dummy).buf(4, moffs).buf(5, C).args(6, R).args(7, N).args(8, K).args(9, E);
    e.groups(MTLSizeMake((N + 63) / 64, std::min(R, (R + bm - 1) / bm + E - 1), 1), MTLSizeMake(32, 2, 2));
  }
  void experts_sorted(Enc& e, const Layer& y, int T) {
    const int R = T * cfg.K, Lat = cfg.Lat, Fe = cfg.Fe;
    struct { int R, E; } sa{R, cfg.E};
    e.k("moe_sort").buf(0, idx).buf(1, moffs).buf(2, mperm).buf(3, minv).args(4, sa);
    e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
    struct { int K, div; } ga{Lat, cfg.K};
    e.k("moe_gather").buf(0, lat).buf(1, mperm).buf(2, mxs).args(3, ga);
    e.threads(MTLSizeMake(Lat, R, 1), MTLSizeMake(256, 1, 1));
    gather_mm(e, BufRef(mxs), y.e1w, y.e1s, eh, R, Fe, Lat);   // sorted rows
    relu2(e, eh, R, Fe, true);
    gather_mm(e, BufRef(eh), y.e2w, y.e2s, ye, R, Lat, Fe);    // sorted rows; nc_moe_comb reads them through inv
  }
  // tests (nc_test moecheck): the first MoE layer's routed experts for T random latent rows and random picks, per pair
  // vs sorted; returns the max |diff| of eh (pre-activation) and of ye, both in pair order
  std::pair<float, float> moe_check(int T) {
    const Layer* y = nullptr;
    for (auto& l : Ls) if (l.b.ffn == 'E') { y = &l; break; }
    const int R = T * cfg.K, Lat = cfg.Lat, Fe = cfg.Fe;
    std::mt19937 rng(1);
    uint16_t* lp = (uint16_t*)lat.contents;
    for (int i = 0; i < T * Lat; i++) { float f = std::uniform_real_distribution<float>(-1, 1)(rng); uint32_t u; memcpy(&u, &f, 4); lp[i] = u >> 16; }
    int* ip = (int*)idx.contents;
    for (int t = 0; t < T; t++) for (int j = 0; j < cfg.K; j++) ip[t * cfg.K + j] = (t * 37 + j * 101) % cfg.E;
    std::vector<uint16_t> eh1(R * (size_t)Fe), ye1(R * (size_t)Lat);
    auto run = [&](bool srt) {
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        if (!srt) {
          gqmv(e, lat, Lat, lhs, idx, y->e1w, y->e1s, eh, R, Fe, Lat);
          gqmv(e, eh, Fe, iota, idx, y->e2w, y->e2s, ye, R, Lat, Fe);
        } else {
          struct { int R, E; } sa{R, cfg.E};
          e.k("moe_sort").buf(0, idx).buf(1, moffs).buf(2, mperm).buf(3, minv).args(4, sa);
          e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
          struct { int K, div; } ga{Lat, cfg.K};
          e.k("moe_gather").buf(0, lat).buf(1, mperm).buf(2, mxs).args(3, ga);
          e.threads(MTLSizeMake(Lat, R, 1), MTLSizeMake(256, 1, 1));
          gather_mm(e, BufRef(mxs), y->e1w, y->e1s, eh, R, Fe, Lat);
          gather_mm(e, BufRef(eh), y->e2w, y->e2s, ye, R, Lat, Fe);
        }
        e.end(); [cb commit]; [cb waitUntilCompleted];
      }
    };
    run(false);
    memcpy(eh1.data(), eh.contents, eh1.size() * 2);
    memcpy(ye1.data(), ye.contents, ye1.size() * 2);
    // NOTE: per-pair ye came from per-pair eh; the sorted ye from sorted eh (same eh values, permuted)
    run(true);
    const int* inv = (const int*)minv.contents;
    float d1 = 0, d2 = 0;
    for (int r = 0; r < R; r++) {
      const int q = inv[r];
      for (int n = 0; n < Fe; n++) d1 = std::max(d1, std::fabs(bf2f(eh1[(size_t)r * Fe + n]) - bf2f(((uint16_t*)eh.contents)[(size_t)q * Fe + n])));
      for (int n = 0; n < Lat; n++) d2 = std::max(d2, std::fabs(bf2f(ye1[(size_t)r * Lat + n]) - bf2f(((uint16_t*)ye.contents)[(size_t)q * Lat + n])));
    }
    const int* off = (const int*)moffs.contents;
    fprintf(stderr, "moe_check T=%d: offsets[0..3] %d %d %d %d, inv[0..3] %d %d %d %d\n", T, off[0], off[1], off[2], off[3], inv[0], inv[1], inv[2], inv[3]);
    return {d1, d2};
  }
  void moe(Enc& e, const Layer& y, int T) {
    const int R = T * cfg.K;
    lin(e, sc, y.gate, rl, T, cfg.E, cfg.D, true);
    NcRoute ra{T, cfg.E, cfg.K, cfg.rscale, cfg.bias_logit ? 1 : 0};
    e.k("nc_topk").buf(0, rl).buf(1, y.rbias).buf(2, idx).buf(3, wt).args(4, ra);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(cfg.E, 1, 1));
    lin(e, sc, y.down, lat, T, cfg.Lat, cfg.D, false, 0, &y.qdown);
    sorted_step = g.nax && T >= sort_min;
    if (sorted_step) experts_sorted(e, y, T);
    else if (moe_grouped) experts_grouped(e, y, T);
    else {
      gqmv(e, lat, cfg.Lat, lhs, idx, y.e1w, y.e1s, eh, R, cfg.Fe, cfg.Lat);
      relu2(e, eh, R, cfg.Fe, true);
      gqmv(e, eh, cfg.Fe, iota, idx, y.e2w, y.e2s, ye, R, cfg.Lat, cfg.Fe);
    }
    NcComb cb{T, cfg.Lat, cfg.K, cfg.eps};
    const int srt = sorted_step ? 1 : 0;
    e.k("nc_moe_comb").buf(0, ye).buf(1, wt).buf(2, y.lnorm).buf(3, lat2).args(4, cb).buf(5, minv).args(6, srt);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
    lin(e, lat2, y.up, u1, T, cfg.D, cfg.Lat, false, 0, &y.qup);
  }

  // A ragged step: sequences, each n rows of tokens at positions pos0.. in its slot (the caller keeps pos0 + n <=
  // max_ctx; every slot at most once). Logits (f32 [n_out][V]): each sequence's last `out` rows, in sequence order.
  // Returns the GPU time in seconds.
  // emb / eix (images): eix[i] >= 0 makes row i take row eix[i] of emb (bf16 [rows][D]) instead of its token's embedding
  struct Seq { int slot, pos0, n; const int* tok; int out = 1; const uint16_t* emb = nullptr; const int* eix = nullptr; };
  double step(const std::vector<Seq>& seqs) {
    int T = 0, n_out = 0, maxn = 0;
    if (tape_on) {
      int rows = 0;
      for (auto& q : seqs) rows += q.n;
      if (rows > tape_rows) { fprintf(stderr, "nemochonk: verify step of %d rows > tape rows %d\n", rows, tape_rows); exit(1); }
    }
    std::vector<int> rt, st, orow;
    for (size_t si = 0; si < seqs.size(); si++) {
      const Seq& q = seqs[si];
      if (q.slot >= n_slots || q.pos0 + q.n > max_ctx || q.out > q.n || q.n < 1) {
        fprintf(stderr, "nemochonk: bad step sequence (slot %d, pos0 %d, n %d)\n", q.slot, q.pos0, q.n);
        exit(1);
      }
      st.insert(st.end(), {T, q.n, q.slot, 0});
      for (int i = 0; i < q.n; i++) rt.insert(rt.end(), {q.slot, q.pos0 + i, i, (int)si});
      for (int i = q.n - q.out; i < q.n; i++) orow.push_back(T + i);
      memcpy((int*)toks.contents + T, q.tok, q.n * 4);
      for (int i = 0; i < q.n; i++) {
        const int k = q.eix ? q.eix[i] : -1;
        ((int*)imap.contents)[T + i] = k;
        if (k >= 0) memcpy((uint16_t*)imgb.contents + (size_t)(T + i) * cfg.D, q.emb + (size_t)k * cfg.D, cfg.D * 2);
      }
      T += q.n;
      maxn = std::max(maxn, q.pos0 + q.n);
    }
    n_out = (int)orow.size();
    short_seqs = (int)(std::find_if(seqs.begin(), seqs.end(), [](const Seq& q) { return q.n > kStepRows; }) - seqs.begin());
    const int S = (int)seqs.size();
    moe_tg = 0;
    for (const Seq& q : seqs) { if (q.n > kGroupRows) break; moe_tg += q.n; }
    // measured (quick64 4k, 2 runs): grouping wins for 1 row (+6%), loses at 4-32 decoders (-5%), so the default
    // groups steps whose grouped rows are <= NC_GROUP_MAX (2); same bits either way
    if (moe_tg > group_max) moe_tg = 0;
    if (T > max_tokens || n_out > max_out || S > max_seqs) {
      fprintf(stderr, "nemochonk: step too large (T %d, n_out %d, S %d)\n", T, n_out, S);
      exit(1);
    }
    memcpy(rtab.contents, rt.data(), rt.size() * 4);
    memcpy(stab.contents, st.data(), st.size() * 4);
    memcpy(otab.contents, orow.data(), orow.size() * 4);
    double t = 0;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      NcEmbed em{T, cfg.D};
      e.k("nc_embed").buf(0, embed).buf(1, toks).buf(2, this->S).args(3, em).buf(4, imap).buf(5, imgb);
      e.threads(MTLSizeMake(cfg.D, T, 1), MTLSizeMake(256, 1, 1));
      // reads and writes: block i's write is fused with the next reads (its FFN read, or block i+1's mixer and
      // shortcut reads, or the head's read) when NC_FUSE is on
      {
        const Layer& y0 = Ls[0];
        read(e, y0.ac.r, y0.anorm, xn, T);
        if (y0.b.ffn == 'E') read(e, y0.sr, y0.snorm, sc, T);
      }
      for (size_t li = 0; li < Ls.size(); li++) {
        const Layer& y = Ls[li];
        const bool moe_l = y.b.ffn == 'E';
        if (y.b.mixer == 'M') gdp(e, y, T, S);
        else attn(e, y, T, maxn);
        // the reads after a write: this block's FFN read, else the next block's mixer (+ shortcut) reads, else the head
        auto next_reads = [&](const Conn& c, id<MTLBuffer> U0, id<MTLBuffer> U1) {
          if (li + 1 < Ls.size()) {
            const Layer& z = Ls[li + 1];
            if (z.b.ffn == 'E') write_read(e, c, U0, U1, T, z.ac.r, z.anorm, xn, z.sr, z.snorm, sc);
            else write_read(e, c, U0, U1, T, z.ac.r, z.anorm, xn);
          } else write_read(e, c, U0, U1, T, fr, fnorm_w, fin);
        };
        if (!y.b.ffn) { next_reads(y.ac, u0, nil); continue; }
        write_read(e, y.ac, u0, nil, T, y.fc.r, y.fnorm, fn);
        if (moe_l) moe(e, y, T);  // routed -> u1
        lin(e, fn, y.W1, ffh, T, y.f1, cfg.D, false, 0, &y.qW1);
        relu2(e, ffh, T, y.f1, false);
        lin(e, ffh, y.W2, u0, T, cfg.D, y.f1, false, 0, &y.qW2);
        next_reads(y.fc, u0, moe_l ? u1 : nil);
      }
      const int D = cfg.D;
      e.k("nc_gather_rows").buf(0, fin).buf(1, otab).buf(2, fout).args(3, D);
      e.threads(MTLSizeMake(D, n_out, 1), MTLSizeMake(256, 1, 1));
      NcMv p{n_out, cfg.V, cfg.D, cfg.D, cfg.V};
      const int R = n_out <= 4 ? 4 : 8;
      e.k(R == 4 ? "nc_mv16_m2" : "nc_mv16_r8_m2").buf(0, fout).buf(1, head).buf(2, logits).args(3, p);
      e.groups(MTLSizeMake((n_out + R - 1) / R, (cfg.V + 7) / 8, 1), MTLSizeMake(256, 1, 1));
      e.end();
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "nemochonk: GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
      t = cb.GPUEndTime - cb.GPUStartTime;
    }
    return t;
  }
  // one sequence: T tokens at pos0 in slot, logits for the last n_out rows
  double step(int slot, const int* tok, int pos0, int T, int n_out, const uint16_t* emb = nullptr, const int* eix = nullptr) {
    return step({Seq{slot, pos0, T, tok, n_out, emb, eix}});
  }
  const float* logit_rows() const { return (const float*)logits.contents; }

  // slot state: zero (a new sequence) / copy (prefix snapshots)
  void zero_slot(int s) {
    const size_t C = cfg.convC(), ssz = (size_t)cfg.gH * cfg.dv * cfg.dk * 4;
    for (int i = 0; i < nG; i++) {
      memset((char*)cst[i].contents + (size_t)s * 3 * C * 4, 0, 3 * C * 4);
      memset((char*)sst[i].contents + (size_t)s * ssz, 0, ssz);
    }
  }
  // ---- NC_W8 (`fast`): MXFP8 copies of the bf16 linears (see Q8)
  const int w8 = knob::i(KN::NC_W8);
  static uint8_t e4m3(float v) {  // round to nearest even, saturating at 448 (e4m3fn)
    static std::vector<float> pos = [] { std::vector<float> t(127); for (int b = 0; b < 127; b++) {
      const int ex = b >> 3, m = b & 7; t[b] = ex == 0 ? m / 8.f * std::ldexp(1.f, -6) : (1 + m / 8.f) * std::ldexp(1.f, ex - 7); } return t; }();
    const uint8_t sgn = v < 0 ? 0x80 : 0;
    float a = std::fabs(v);
    if (!(a < 448.f)) return sgn | 0x7E;
    int lo = int(std::upper_bound(pos.begin(), pos.end(), a) - pos.begin()) - 1;  // pos[lo] <= a < pos[lo + 1]
    if (lo < 0) return sgn;
    if (lo >= 126) return sgn | 126;
    const float d0 = a - pos[lo], d1 = pos[lo + 1] - a;
    const int b = d0 < d1 ? lo : d1 < d0 ? lo + 1 : ((lo & 1) == 0 ? lo : lo + 1);
    return sgn | (uint8_t)b;
  }
  // W bf16 [N][K] (device buffer) -> Q8; qs: the checkpoint's f32 scales [N][K / 32] (powers of two), or computed
  Q8 make_q8(id<MTLBuffer> W, int N, int K, const std::vector<float>* qs) {
    if (qs && qs->empty()) qs = nullptr;  // no checkpoint scales: computed per 1x32 block
    Q8 q;
    q.w = bufb((size_t)N * K);
    q.s = bufb((size_t)N * K / 32);
    const uint16_t* w = (const uint16_t*)W.contents;
    uint8_t* qw = (uint8_t*)q.w.contents;
    uint8_t* sw = (uint8_t*)q.s.contents;
    const int G = K / 32;
    auto job = [&](int n0, int n1) {
      for (int n = n0; n < n1; n++)
        for (int gi = 0; gi < G; gi++) {
          const uint16_t* r = w + (size_t)n * K + gi * 32;
          float sc;
          if (qs) sc = (*qs)[(size_t)n * G + gi];
          else {
            float am = 0;
            for (int j = 0; j < 32; j++) am = std::max(am, std::fabs(bf2f(r[j])));
            sc = am > 0 ? std::ldexp(1.f, (int)std::ceil(std::log2(am / 448.f))) : 1.f;
          }
          int ex = 0;
          const float fr = std::frexp(sc, &ex);  // sc = fr * 2^ex, fr = 0.5 for a power of two
          if (fr != 0.5f) { fprintf(stderr, "nemochonk: NC_W8: a block scale is not a power of two\n"); exit(1); }
          sw[(size_t)n * G + gi] = (uint8_t)(127 + ex - 1);
          for (int j = 0; j < 32; j++) qw[(size_t)n * K + gi * 32 + j] = e4m3(bf2f(r[j]) / sc);
        }
    };
    std::vector<std::thread> th;
    const int nt = 16;
    for (int i = 0; i < nt; i++) th.emplace_back(job, (int)((long)N * i / nt), (int)((long)N * (i + 1) / nt));
    for (auto& t : th) t.join();
    weight_bytes += (size_t)N * K + (size_t)N * K / 32;
    return q;
  }
  std::vector<float> qscales(const Tensors& ts, const std::vector<std::string>& names) {
    std::vector<float> v;
    for (auto& n : names) {
      const std::string k = n.substr(0, n.size() - std::string("weight").size()) + "qscale_weight";
      if (!ts.has(k)) return {};  // no checkpoint scales (Flash: plain bf16 linears): computed scales
      auto x = ts.f32(k);
      v.insert(v.end(), x.begin(), x.end());
    }
    return v;
  }
  void quant_w8(const Tensors& ts) {
    if (!w8) return;
    const int D = cfg.D;
    auto both = [&](Layer& y, const std::string& M, const std::string& F) {
      if (y.b.mixer == '*') {
        auto s1 = qscales(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight"});
        y.qWp = make_q8(y.Wp, y.np, D, &s1);
        auto s2 = qscales(ts, {M + "attention.wo.weight"});
        y.qWo = make_q8(y.Wo, D, cfg.H * cfg.Dh, &s2);
        auto s3 = qscales(ts, {M + "attention.indexer.wq_b.weight"});
        y.qixq = make_q8(y.ixq, cfg.ixH * 128, D, s3.empty() ? nullptr : &s3);
      } else if (w8 >= 2) {
        y.qWp = make_q8(y.Wp, y.np, D, nullptr);
        y.qWo = make_q8(y.Wo, D, cfg.gH * cfg.dv, nullptr);
      }
      if (y.b.ffn == '-') {
        auto a = qscales(ts, {F + "ffn.ffn.w1.weight"}), b = qscales(ts, {F + "ffn.ffn.w2.weight"});
        y.qW1 = make_q8(y.W1, y.f1, D, &a);
        y.qW2 = make_q8(y.W2, D, y.f1, &b);
      } else if (y.b.ffn == 'E') {
        auto a = qscales(ts, {F + "shared_experts.w1.weight"}), b = qscales(ts, {F + "shared_experts.w2.weight"});
        y.qW1 = make_q8(y.W1, y.f1, D, &a);
        y.qW2 = make_q8(y.W2, D, y.f1, &b);
        if (w8 >= 2) { y.qdown = make_q8(y.down, cfg.Lat, D, nullptr); y.qup = make_q8(y.up, D, cfg.Lat, nullptr); }
      }
    };
    for (Layer& y : Ls) both(y, "layers." + std::to_string(y.b.mi) + ".", "layers." + std::to_string(y.b.fi) + ".");
    if (has_mtp) both(mtp, "mtp_layers.0.", "mtp_layers.0.");
    fprintf(stderr, "nemochonk: NC_W8=%d: MXFP8 copies made (%.1f GiB of weights in all)\n", w8, weight_bytes / 1073741824.0);
  }

  // ---- MTP drafter
  void load_mtp(const Tensors& ts) {
    const std::string M = "mtp_layers.0.";
    if (!ts.has(M + "attention.wq.weight")) { fprintf(stderr, "nemochonk: no MTP head in the checkpoint\n"); exit(1); }
    Layer& y = mtp;
    y.b = {'*', 'E', -1, -1};
    y.aidx = nA;
    y.anorm = load(ts, {M + "attention_norm.weight"});
    size_t r = 0;
    y.Wp = load(ts, {M + "attention.wq.weight", M + "attention.wk.weight", M + "attention.wv.weight"}, &r);
    y.np = (int)r;
    y.Wo = load(ts, {M + "attention.wo.weight"});
    const std::string I = M + "attention.indexer.";
    y.ixqn_w = load(ts, {I + "q_input_norm.weight"});
    y.ixqn_b = load(ts, {I + "q_input_norm.bias"});
    y.ixq = load(ts, {I + "wq_b.weight"});
    y.ixkw = load(ts, {I + "wk.weight", I + "weights_proj.weight"});
    y.ixkn_w = load(ts, {I + "k_norm.weight"});
    y.ixkn_b = load(ts, {I + "k_norm.bias"});
    y.fnorm = load(ts, {M + "ffn_norm.weight"});
    mtp_shortcut = ts.has(M + "shortcut_moe_pre_norm.weight");  // Flash: none (the router reads the FFN norm)
    if (mtp_shortcut) y.snorm = load(ts, {M + "shortcut_moe_pre_norm.weight"});
    y.gate = load(ts, {M + "gate.weight"});
    y.rbias = loadf(ts, M + "router_biases");
    y.down = load(ts, {M + "routed_expert_down_proj.weight"});
    y.up = load(ts, {M + "routed_expert_up_proj.weight"});
    y.lnorm = load(ts, {M + "routed_expert_norm.weight"});
    y.W1 = load(ts, {M + "shared_experts.w1.weight"});
    y.W2 = load(ts, {M + "shared_experts.w2.weight"});
    y.f1 = (int)ts.info(M + "shared_experts.w1.weight").shape[0];
    auto stack = [&](const char* w, const char* suffix) {
      std::vector<std::string> n;
      for (int e = 0; e < cfg.E; e++) n.push_back(M + "experts." + std::to_string(e) + "." + w + ".weight" + suffix);
      return n;
    };
    y.e1w = load(ts, stack("w1", "")); y.e1s = load(ts, stack("w1", "_scale"));
    y.e2w = load(ts, stack("w2", "")); y.e2s = load(ts, stack("w2", "_scale"));
    mtp_lin = load(ts, {"mtp_linear.weight"});
    mtp_ne = load(ts, {"mtp_norm_e.weight"});
    mtp_nh = load(ts, {"mtp_norm_h.weight"});
    mtp_nf = load(ts, {"mtp_norm.weight"});
    has_mtp = true;
    const size_t T = max_tokens, D = cfg.D;
    mcat = bufb(T * 2 * D * 2); mres = bufb(T * D * 4); mh = bufb(T * D * 2); dlog = bufb((size_t)n_slots * cfg.V * 4);
    mhin = bufb(T * D * 2);
    fprintf(stderr, "nemochonk: MTP head loaded (%.1f GiB of weights in all)\n", weight_bytes / 1073741824.0);
  }
  // One drafter pass over n rows of the sequence in `slot`: row i pairs the hidden H[i] (bf16 [n][D]: the target's
  // final-norm output at position pos0 + i, or the drafter's own output for depth > 1) with tok[i] (the token at
  // position pos0 + i + 1) and writes the drafter's K / V / indexer key at cache position pos0 + i. The last row's
  // output hidden goes to mh (row n - 1) and its logits to dlog. Returns the GPU time.
  double draft(int slot, const int* tok, BufRef H, int pos0, int n) {
    std::vector<DRow> rows;
    for (int i = 0; i < n; i++) rows.push_back({slot, pos0 + i, tok[i]});
    return draft(rows, H, {n - 1});
  }
  // drafter pass over rows of several sequences (row i: slot, cache position, input token; hidden H[i]); logits for
  // the rows in `outs` go to dlog rows 0.. in that order (and their output hiddens stay in mh at their row)
  struct DRow { int slot, pos, tok; };
  double draft(const std::vector<DRow>& rows, BufRef H, const std::vector<int>& outs) {
    const int D = cfg.D, n = (int)rows.size();
    std::vector<int> rt, tk(n);
    for (int i = 0; i < n; i++) { rt.insert(rt.end(), {rows[i].slot, rows[i].pos, i, 0}); tk[i] = rows[i].tok; }
    memcpy(rtab.contents, rt.data(), rt.size() * 4);
    const int* tok = tk.data();
    int maxn = 0;
    for (auto& r : rows) maxn = std::max(maxn, r.pos + 1);
    memcpy(otab.contents, outs.data(), outs.size() * 4);
    for (int i = 0; i < n; i++) ((int*)toks.contents)[i] = tok[i] >= cfg.V ? 10 : tok[i];  // image rows: the [IMG] embedding
    moe_tg = n <= kGroupRows ? n : 0;
    double t = 0;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      NcRms re{n, D, D, 2 * D, cfg.eps}, rh{n, D, D, 2 * D, cfg.eps}, rf{n, D, D, D, cfg.eps};
      e.k("nc_rms_e").buf(0, embed).buf(1, mtp_ne).buf(2, mcat).args(3, re).buf(4, toks);
      e.groups(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
      e.k("nc_rms_b").buf(0, H).buf(1, mtp_nh).buf(2, BufRef(mcat, (size_t)D * 2)).args(3, rh).buf(4, toks);
      e.groups(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
      lin(e, mcat, mtp_lin, u0, n, D, 2 * D);
      struct I4 { int x, y, z, w; };
      const I4 set{n * D, 0, 1, 0}, add1{n * D, 1, 1, 0}, add2{n * D, 1, 2, 0};
      e.k("nc_resid").buf(0, mres).buf(1, u0).buf(2, u0).args(3, set);
      e.threads(MTLSizeMake(n * D, 1, 1), MTLSizeMake(256, 1, 1));
      const Layer& y = mtp;
      e.k("nc_rms_f").buf(0, mres).buf(1, y.anorm).buf(2, xn).args(3, rf).buf(4, toks);
      e.groups(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
      if (mtp_shortcut) {
        e.k("nc_rms_f").buf(0, mres).buf(1, y.snorm).buf(2, sc).args(3, rf).buf(4, toks);  // shortcut: the layer input
        e.groups(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
      }
      attn(e, y, n, maxn);  // -> u0
      e.k("nc_resid").buf(0, mres).buf(1, u0).buf(2, u0).args(3, add1);
      e.threads(MTLSizeMake(n * D, 1, 1), MTLSizeMake(256, 1, 1));
      e.k("nc_rms_f").buf(0, mres).buf(1, y.fnorm).buf(2, fn).args(3, rf).buf(4, toks);
      e.groups(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
      if (!mtp_shortcut) {  // no shortcut: the router and latent read the FFN norm (llama.cpp build_mtp)
        e.k("nc_rms_f").buf(0, mres).buf(1, y.fnorm).buf(2, sc).args(3, rf).buf(4, toks);
        e.groups(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
      }
      moe(e, y, n);  // routed -> u1
      lin(e, fn, y.W1, ffh, n, y.f1, D, false, 0, &y.qW1);
      relu2(e, ffh, n, y.f1, false);
      lin(e, ffh, y.W2, u0, n, D, y.f1, false, 0, &y.qW2);
      e.k("nc_resid").buf(0, mres).buf(1, u0).buf(2, u1).args(3, add2);
      e.threads(MTLSizeMake(n * D, 1, 1), MTLSizeMake(256, 1, 1));
      e.k("nc_rms_f").buf(0, mres).buf(1, mtp_nf).buf(2, mh).args(3, rf).buf(4, toks);
      e.groups(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
      const int no = (int)outs.size();
      e.k("nc_gather_rows").buf(0, mh).buf(1, otab).buf(2, fout).args(3, D);
      e.threads(MTLSizeMake(D, no, 1), MTLSizeMake(256, 1, 1));
      NcMv p{no, cfg.V, D, D, cfg.V};
      e.k(no <= 4 ? "nc_mv16_m2" : "nc_mv16_r8_m2").buf(0, fout).buf(1, head).buf(2, dlog).args(3, p);
      e.groups(MTLSizeMake((no + (no <= 4 ? 3 : 7)) / (no <= 4 ? 4 : 8), (cfg.V + 7) / 8, 1), MTLSizeMake(256, 1, 1));
      e.end();
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "nemochonk: GPU error (draft): %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
      t = cb.GPUEndTime - cb.GPUStartTime;
    }
    return t;
  }
  const float* draft_logits() const { return (const float*)dlog.contents; }
  // the target's final-norm rows of the last step (the drafter's hidden input)
  BufRef fin_rows(int r0) const { return BufRef(fin, (size_t)r0 * cfg.D * 2); }
  BufRef mtp_hidden(int row) const { return BufRef(mh, (size_t)row * cfg.D * 2); }

  // ---- speculative verify: tapes for up to `rows` verify rows; set_tape(true) makes the next steps write them (the
  // step's first sequence); commit_rows(slot, k) sets the slot's GDP state to the state after verify row k
  void enable_spec(int rows) {
    tape_rows = rows;
    const size_t C = cfg.convC(), ss = (size_t)cfg.gH * cfg.dv * cfg.dk * 4;
    for (int i = 0; i < nG; i++) { tapes.push_back(bufb(rows * ss)); tapec.push_back(bufb((size_t)rows * 3 * C * 4)); }
  }
  void set_tape(bool on) { tape_on = on; }
  int tape_capacity() const { return tape_rows; }
  double commit_rows(int slot, int k) {
    const size_t C = cfg.convC(), ss = (size_t)cfg.gH * cfg.dv * cfg.dk;
    double t = 0;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      const uint n1 = (uint)ss, n2 = (uint)(3 * C);
      for (int i = 0; i < nG; i++) {
        e.k("nc_copy_f").buf(0, BufRef(tapes[i], (size_t)k * ss * 4)).buf(1, BufRef(sst[i], (size_t)slot * ss * 4)).args(2, n1);
        e.threads(MTLSizeMake(n1, 1, 1), MTLSizeMake(256, 1, 1));
        e.k("nc_copy_f").buf(0, BufRef(tapec[i], (size_t)k * 3 * C * 4)).buf(1, BufRef(cst[i], (size_t)slot * 3 * C * 4)).args(2, n2);
        e.threads(MTLSizeMake(n2, 1, 1), MTLSizeMake(256, 1, 1));
      }
      e.end();
      [cb commit];
      [cb waitUntilCompleted];
      t = cb.GPUEndTime - cb.GPUStartTime;
    }
    return t;
  }

  // a slot's recurrent state (GDP conv + delta states) to / from host memory: the prefix snapshot at a prompt's end
  // (K/V and indexer keys are position-indexed, so the rows before the snapshot stay valid)
  size_t state_bytes() const { return (size_t)nG * gdp_slot_bytes(); }
  void save_state(int s, std::vector<char>& out) const {
    const size_t C = cfg.convC(), cb = 3 * C * 4, sb = (size_t)cfg.gH * cfg.dv * cfg.dk * 4;
    out.resize(state_bytes());
    char* o = out.data();
    for (int i = 0; i < nG; i++) {
      memcpy(o, (char*)cst[i].contents + (size_t)s * cb, cb); o += cb;
      memcpy(o, (char*)sst[i].contents + (size_t)s * sb, sb); o += sb;
    }
  }
  void load_state(int s, const std::vector<char>& in) {
    const size_t C = cfg.convC(), cb = 3 * C * 4, sb = (size_t)cfg.gH * cfg.dv * cfg.dk * 4;
    const char* o = in.data();
    for (int i = 0; i < nG; i++) {
      memcpy((char*)cst[i].contents + (size_t)s * cb, o, cb); o += cb;
      memcpy((char*)sst[i].contents + (size_t)s * sb, o, sb); o += sb;
    }
  }
  void copy_slot(int src, int dst, int n_pos) {  // GDP states and the first n_pos K/V rows
    const size_t C = cfg.convC(), ssz = (size_t)cfg.gH * cfg.dv * cfg.dk * 4, kv = (size_t)max_ctx * cfg.Dh * 2;
    for (int i = 0; i < nG; i++) {
      memcpy((char*)cst[i].contents + (size_t)dst * 3 * C * 4, (char*)cst[i].contents + (size_t)src * 3 * C * 4, 3 * C * 4);
      memcpy((char*)sst[i].contents + (size_t)dst * ssz, (char*)sst[i].contents + (size_t)src * ssz, ssz);
    }
    for (size_t i = 0; i < ixk.size(); i++)
      memcpy((char*)ixk[i].contents + (size_t)dst * max_ctx * 512, (char*)ixk[i].contents + (size_t)src * max_ctx * 512, (size_t)n_pos * 512);
    for (int i = 0; i < nA; i++) {
      memcpy((char*)kc[i].contents + dst * kv, (char*)kc[i].contents + src * kv, (size_t)n_pos * cfg.Dh * 2);
      memcpy((char*)vc[i].contents + dst * kv, (char*)vc[i].contents + src * kv, (size_t)n_pos * cfg.Dh * 2);
    }
  }
};

}  // namespace nc

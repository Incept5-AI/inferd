// Qwen3.8-27B (qwen3_5_text): 64 layers, every 4th full attention, the rest Gated DeltaNet.
#include "model.h"

#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstring>

#include "ckpt.h"
#include "gemv.h"


extern int g_attn16;  // attn.cu: bf16-KV page-aware attention kernel (ATTN16=1, KV8=0)

static float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

namespace {
struct Loader {
  Checkpoint& T;
  std::string pre;
  size_t bytes = 0;

  void* up(const STensor& s) {
    void* d = dalloc<uint8_t>(s.bytes);
    CK(cudaMemcpy(d, s.data, s.bytes, cudaMemcpyHostToDevice));
    bytes += s.bytes;
    return d;
  }
  bf16* bf(const std::string& k) {
    auto& s = T.get(k);
    if (s.dtype != "BF16") DIE("%s: expected BF16, got %s", k.c_str(), s.dtype.c_str());
    return (bf16*)up(s);
  }
  float* f32_from_bf16(const std::string& k, float (*fn)(float) = nullptr) {
    auto& s = T.get(k);
    std::vector<float> v(s.numel());
    const uint16_t* p = (const uint16_t*)s.data;
    for (size_t i = 0; i < v.size(); i++) v[i] = fn ? fn(bf2f(p[i])) : bf2f(p[i]);
    float* d = dalloc<float>(v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
  }
  // FP8 per-channel linear(s), concatenated along N.
  Fp8W lfp8(const std::vector<std::string>& names) {
    Fp8W w;
    int K = -1;
    for (auto& n : names) {
      auto& s = T.get(n + ".weight");
      if (s.dtype != "F8_E4M3") DIE("%s: expected F8_E4M3", n.c_str());
      if (K >= 0 && K != s.shape[1]) DIE("K mismatch in concat");
      K = (int)s.shape[1];
      w.N += (int)s.shape[0];
    }
    w.K = K;
    w.q = dalloc<fp8>((size_t)w.N * K);
    w.scale = dalloc<float>(w.N);
    size_t row = 0;
    for (auto& n : names) {
      auto& s = T.get(n + ".weight");
      auto& sc = T.get(n + ".weight_scale");
      CK(cudaMemcpy(w.q + row * K, s.data, s.bytes, cudaMemcpyHostToDevice));
      std::vector<float> f(s.shape[0]);
      for (size_t i = 0; i < f.size(); i++) f[i] = bf2f(((const uint16_t*)sc.data)[i]);
      CK(cudaMemcpy(w.scale + row, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
      row += s.shape[0];
      bytes += s.bytes;
    }
    return w;
  }
  Fp4W lfp4(const std::string& n) {
    Fp4W w;
    auto& q = T.get(n + ".weight_packed");
    auto& sc = T.get(n + ".weight_scale");
    w.N = (int)q.shape[0];
    w.K = (int)q.shape[1] * 2;
    w.q = (uint8_t*)up(q);
    std::vector<uint8_t> sw(sf_bytes(w.N, w.K), 0);
    const uint8_t* src = sc.data;
    int nkb = w.K / 16;
    for (int r = 0; r < w.N; r++)
      for (int kb = 0; kb < nkb; kb++) sw[sf_offset_host(r, kb, w.K)] = src[(size_t)r * nkb + kb];
    w.sf = dalloc<uint8_t>(sw.size());
    CK(cudaMemcpy(w.sf, sw.data(), sw.size(), cudaMemcpyHostToDevice));
    bytes += sw.size();
    w.alpha_w = 1.f / *(const float*)T.get(n + ".weight_global_scale").data;
    w.gin = *(const float*)T.get(n + ".input_global_scale").data;
    return w;
  }
};
}  // namespace

void Model::load(const std::string& dir, int max_rows_, int max_logits_, int max_slots_, size_t kv_bytes, int n_snap_) {
  n_snap = n_snap_;
  auto t0 = std::chrono::steady_clock::now();
  max_rows = max_rows_;
  max_logits = max_logits_;
  max_slots = max_slots_;
  st = 0;  // load on the legacy stream: ordered with the loader's cudaMemcpy/cudaMemset (see fn_model.cu)
  Checkpoint T;
  T.open(dir);
  // a converted checkpoint without calibrated k_scale / v_scale (HF block FP8, bf16, GGUF) carries 1.0: fine for bf16
  // KV, wrong for fp8 KV (the calibrated 27B scales are ~0.03). KV_SCALES=<checkpoint with them> supplies them.
  if (env_int("KV8", 0) && T.kv_scales_default() && !env_int("KV8_UNCALIBRATED", 0))
    DIE("KV8=1 needs calibrated k_scale / v_scale, which %s does not carry: set KV_SCALES=<a 27B checkpoint dir with "
        "them, e.g. unsloth/Qwen3.8-27B-NVFP4>, or KV8=0 (KV8_UNCALIBRATED=1 runs with 1.0)", dir.c_str());
  Loader ld{T};
  const std::string P = "model.language_model.";
  embed = ld.bf(P + "embed_tokens.weight");
  fnorm = ld.bf(P + "norm.weight");
  lm_head = ld.lfp8({"lm_head"});
  L.resize(n_layers);
  int n_att = 0, n_gdn = 0;
  for (int i = 0; i < n_layers; i++) {
    Layer& l = L[i];
    std::string p = P + "layers." + std::to_string(i) + ".";
    l.gdn = (i % 4) != 3;
    l.ln1 = ld.bf(p + "input_layernorm.weight");
    l.ln2 = ld.bf(p + "post_attention_layernorm.weight");
    if (l.gdn) {
      std::string a = p + "linear_attn.";
      l.qkvz = ld.lfp8({a + "in_proj_qkv", a + "in_proj_z"});
      l.out = ld.lfp8({a + "out_proj"});
      auto& wb = T.get(a + "in_proj_b.weight");
      auto& wa = T.get(a + "in_proj_a.weight");
      l.ab = dalloc<bf16>(2 * GDN_VH * HID);
      CK(cudaMemcpy(l.ab, wb.data, wb.bytes, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(l.ab + GDN_VH * HID, wa.data, wa.bytes, cudaMemcpyHostToDevice));
      l.convw = ld.bf(a + "conv1d.weight");
      l.negA = ld.f32_from_bf16(a + "A_log", [](float x) { return -expf(x); });
      l.dtb = ld.f32_from_bf16(a + "dt_bias");
      l.gnorm = ld.bf(a + "norm.weight");
      n_gdn++;
    } else {
      std::string a = p + "self_attn.";
      l.qkv = ld.lfp8({a + "q_proj", a + "k_proj", a + "v_proj"});
      l.o = ld.lfp8({a + "o_proj"});
      l.qn = ld.bf(a + "q_norm.weight");
      l.kn = ld.bf(a + "k_norm.weight");
      l.kscale = bf2f(*(const uint16_t*)T.get(a + "k_scale").data);
      l.vscale = bf2f(*(const uint16_t*)T.get(a + "v_scale").data);
      n_att++;
    }
    std::string m = p + "mlp.";
    if (T.has(m + "gate_proj.weight_packed")) {
      l.gate.fp4 = l.up.fp4 = l.down.fp4 = true;
      l.gate.f4 = ld.lfp4(m + "gate_proj");
      l.up.f4 = ld.lfp4(m + "up_proj");
      l.down.f4 = ld.lfp4(m + "down_proj");
      if (i == 0)
        fprintf(stderr, "layer0 nvfp4 gin gate/up/down %.3f %.3f %.3f  1/gw %.3e %.3e %.3e\n", l.gate.f4.gin,
                l.up.f4.gin, l.down.f4.gin, l.gate.f4.alpha_w, l.up.f4.alpha_w, l.down.f4.alpha_w);
    } else {
      l.gate.f8 = ld.lfp8({m + "gate_proj", m + "up_proj"});
      l.down.f8 = ld.lfp8({m + "down_proj"});
    }
  }
  CK(cudaDeviceSynchronize());
  T.done();
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  // advise the kernel to drop the file's page cache (unified memory: don't hold the weights twice)
  {
    int fd = ::open((dir + "/model.safetensors").c_str(), O_RDONLY);
    if (fd >= 0) {
      posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      ::close(fd);
    }
  }
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "loaded %.2f GB of weights in %.1f s (%d attention, %d GDN layers)%s\n", ld.bytes / 1e9, secs, n_att,
          n_gdn, T.stats().c_str());

  // ---- caches
  kv8 = env_int("KV8", 0);
  size_t page_bytes = (size_t)n_att * 2 * ATT_KVH * PAGE * ATT_D * kv_esz();
  n_pages = (int)(kv_bytes / page_bytes);
  max_pages = cdiv(262144, PAGE);
  for (int i = 0; i < n_att; i++) {
    kc.push_back(dalloc<uint8_t>((size_t)n_pages * ATT_KVH * PAGE * ATT_D * kv_esz()));
    vc.push_back(dalloc<uint8_t>((size_t)n_pages * ATT_KVH * PAGE * ATT_D * kv_esz()));
  }
  {
    const char* e = getenv("STATE");
    std::string sv = e ? e : "fp32";
    state_dtype = sv == "bf16" ? 1 : sv == "fp16" ? 2 : 0;
  }
  for (int i = 0; i < n_gdn; i++) {
    gstate.push_back(dalloc<uint8_t>((size_t)(max_slots + n_snap) * GDN_VH * GDN_DK * GDN_DV * state_esz()));
    cstate.push_back(dalloc<bf16>((size_t)(max_slots + n_snap) * 3 * GDN_CONV));
    pconv.push_back(dalloc<bf16>((size_t)max_slots * MAXP * GDN_CONV));
    pend.push_back(dalloc<float>((size_t)max_slots * MAXP * GDN_VH * PEND_W));
  }
  block_table = dalloc<int>((size_t)max_slots * max_pages);
  h_block_table.assign((size_t)max_slots * max_pages, 0);
  CK(cudaMemset(block_table, 0, (size_t)max_slots * max_pages * 4));
  fprintf(stderr, "KV pool (%s): %d pages x %d tokens = %d tokens (%.1f GiB); GDN state %.1f GiB for %d slots\n", kv8 ? "fp8" : "bf16", n_pages,
          PAGE, n_pages * PAGE, (double)n_pages * page_bytes / (1 << 30),
          (double)n_gdn * (max_slots + n_snap) * (GDN_VH * GDN_DK * GDN_DV * state_esz() + 3 * GDN_CONV * 2) / (1 << 30),
          max_slots + n_snap);
  if (g_attn16) fprintf(stderr, "attention: attn_fa16 (ATTN16=1, bf16 KV)\n");

  // ---- step buffers
  int R = max_rows, Rp = (int)align_up(R, 128);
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
  for (int i = 0; i < NSTAGE; i++) {
    CK(cudaMallocHost(&h_pinned[i], sizeof(int) * (13 * R + 1 + max_logits)));
    CK(cudaMallocHost(&h_bt_pinned[i], sizeof(int) * (size_t)max_slots * max_pages));
    CK(cudaEventCreateWithFlags(&stage_ev[i], cudaEventDisableTiming));
  }
  x = dalloc<bf16>((size_t)R * HID);
  h = dalloc<bf16>((size_t)R * HID);
  big = dalloc<bf16>((size_t)R * 2 * INTER);  // qkvz / qkv / gate|up
  big2 = dalloc<bf16>((size_t)R * INTER);     // nvfp4 up
  conv_out = dalloc<bf16>((size_t)R * GDN_CONV);
  ab = dalloc<bf16>((size_t)R * 2 * GDN_VH);
  chist = dalloc<bf16>((size_t)R * 3 * GDN_CONV);
  mix = dalloc<bf16>((size_t)R * GDN_Z);
  qbuf = dalloc<bf16>((size_t)R * ATT_QH * ATT_D);
  xl = dalloc<bf16>((size_t)max_logits * HID);
  a8.q = dalloc<fp8>((size_t)R * INTER);
  a8.scale = dalloc<float>(R);
  a8b.q = dalloc<fp8>((size_t)R * INTER);
  a8b.scale = dalloc<float>(R);
  a4.q = dalloc<uint8_t>((size_t)Rp * INTER / 2);
  a4.sf = dalloc<uint8_t>(sf_bytes(Rp, INTER));
  a4b.q = dalloc<uint8_t>((size_t)Rp * INTER / 2);
  a4b.sf = dalloc<uint8_t>(sf_bytes(Rp, INTER));
  logits = dalloc<bf16>((size_t)max_logits * VOCAB);
  d_argmax = dalloc<int>(max_logits);
  gemm_init(256 << 20);
  gemv_init(64 << 20);
  if (g_gemv || g_exact)
    for (auto& l : L)
      if (l.gate.fp4) gemv_prepare_fp4(l.gate.f4), gemv_prepare_fp4(l.up.f4), gemv_prepare_fp4(l.down.f4);
  attn.init(1 << 16, 1 << 13);
  gchunk.init(R, std::max(max_slots, 64));
  d_seqchunk = dalloc<int>(R);
  CK(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, 0));
  fprintf(stderr, "device memory allocated: %.1f GiB (preset %s)\n", DevMem::total() / double(1 << 30),
          g_exact_mode == 1 ? "exact: bf16 activations" : g_exact_mode == 2 ? "mixed: bf16 activations up to 8 rows, activation quant in prefill" : "fast: checkpoint activation quant");
}

void Model::enable_capture(const std::vector<int>& layers) {
  cap_layers = layers;
  hcap = dalloc<bf16>((size_t)max_rows * layers.size() * HID);
}

void Model::copy_slot(int src, int dst) {
  size_t sb = (size_t)GDN_VH * GDN_DK * GDN_DV * state_esz(), cb = (size_t)3 * GDN_CONV * 2;
  for (auto p : gstate) CK(cudaMemcpyAsync((uint8_t*)p + dst * sb, (uint8_t*)p + src * sb, sb, cudaMemcpyDeviceToDevice, st));
  for (auto p : cstate) CK(cudaMemcpyAsync((uint8_t*)p + dst * cb, (uint8_t*)p + src * cb, cb, cudaMemcpyDeviceToDevice, st));
}

void Model::copy_page(int src, int dst) {
  size_t pb = (size_t)ATT_KVH * PAGE * ATT_D * kv_esz();
  for (size_t i = 0; i < kc.size(); i++) {
    CK(cudaMemcpyAsync((uint8_t*)kc[i] + dst * pb, (uint8_t*)kc[i] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync((uint8_t*)vc[i] + dst * pb, (uint8_t*)vc[i] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
  }
}

void Model::reset_slot(int slot) {
  size_t sb = (size_t)GDN_VH * GDN_DK * GDN_DV * state_esz();
  for (auto p : gstate) CK(cudaMemsetAsync((uint8_t*)p + (size_t)slot * sb, 0, sb, st));
  for (auto p : cstate) CK(cudaMemsetAsync(p + (size_t)slot * 3 * GDN_CONV, 0, 3 * GDN_CONV * 2, st));
}

int Model::forward(const StepHost& hs) {
  int M = (int)hs.tokens.size(), ns = (int)hs.seq_slot.size(), nl = (int)hs.logit_rows.size();
  if (M > max_rows || nl > max_logits) DIE("step too large: %d rows, %d logits", M, nl);
  // upload step description (one pinned staging buffer, several async copies)
  // staging buffer i may still be read by an earlier step's async copies: wait for them first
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
  // GDN path per sequence: chunked for long non-speculative runs of rows (prefill), recurrent otherwise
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
  sd.row_rope3 = nullptr;
  if (!hs.rope3.empty()) {
    put(d_rope3, hs.rope3);
    sd.row_rope3 = d_rope3;
  }

  bool attn_v1 = env_int("ATTN_V1", 0);
  if (!attn_v1) {
    attn.plan(hs, n_sm);
    attn.upload(st);
  }
  CK(cudaEventRecord(stage_ev[si], st));
  k_embed(d_tok, embed, x, M, st);
  // image rows: input embeddings from the request (pageable host memory: the copy is ordered on st)
  for (const EmbRun& e : hs.emb)
    CK(cudaMemcpyAsync(x + (size_t)e.row * HID, e.src, (size_t)e.n * HID * 2, cudaMemcpyHostToDevice, st));
  int ia = 0, ig = 0;
  for (int i = 0; i < n_layers; i++) {
    Layer& l = L[i];
    if (l.gdn) {
      k_rmsnorm_fp8(x, l.ln1, M, h, a8.q, a8.scale, st);
      if (exact_rows(M)) linx8(h, l.qkvz, big, nullptr, M, st);
      else lin8(a8, l.qkvz, big, nullptr, M, st);  // [M, 16384] = qkv | z
      if (M > 32) gemm_bf16(h, l.ab, ab, M, 2 * GDN_VH, HID, st);
      else k_gemv_bf16(h, l.ab, M, 2 * GDN_VH, HID, ab, st);
      k_gdn_conv(sd, big, l.qkvz.N, l.convw, cstate[ig], pconv[ig], chist, conv_out, st);
      k_gdn_recur(sd, conv_out, ab, big + GDN_CONV, l.qkvz.N, l.negA, l.dtb, l.gnorm, gstate[ig], state_dtype, pend[ig],
                  mix, st);
      gchunk.run(sd, conv_out, ab, big + GDN_CONV, l.qkvz.N, l.negA, l.dtb, l.gnorm, gstate[ig], state_dtype, mix, st);
      if (exact_rows(M)) {
        linx8(mix, l.out, x, x, M, st);
      } else {
        k_quant_fp8(mix, M, GDN_Z, a8b.q, a8b.scale, st);
        lin8(a8b, l.out, x, x, M, st);
      }
      ig++;
    } else {
      k_rmsnorm_fp8(x, l.ln1, M, g_exact ? h : nullptr, a8.q, a8.scale, st);
      if (exact_rows(M)) linx8(h, l.qkv, big, nullptr, M, st);
      else lin8(a8, l.qkv, big, nullptr, M, st);
      k_attn_prep(sd, big, l.qn, l.kn, qbuf, kc[ia], vc[ia], kv8, l.kscale, l.vscale, st);
      if (attn_v1 && !kv8) k_attn(sd, qbuf, big, (bf16*)kc[ia], (bf16*)vc[ia], mix, st);
      else attn.run(sd, qbuf, big, kc[ia], vc[ia], mix, kv8, l.kscale, l.vscale, st);
      if (exact_rows(M)) {
        linx8(mix, l.o, x, x, M, st);
      } else {
        k_quant_fp8(mix, M, ATT_QH * ATT_D, a8b.q, a8b.scale, st);
        lin8(a8b, l.o, x, x, M, st);
      }
      ia++;
    }
    if (exact_rows(M)) {  // bf16 activations; weights as exact bf16 values, scales in the fp32 epilogue
      k_rmsnorm_fp8(x, l.ln2, M, h, a8.q, a8.scale, st);
      if (l.gate.fp4) {
        linx4(h, l.gate.f4, big, nullptr, M, st);
        linx4(h, l.up.f4, big2, nullptr, M, st);
        k_silu_mul_bf16(big, big2, INTER, M, INTER, big, st);  // in place: same index
        linx4(big, l.down.f4, x, x, M, st);
      } else {
        linx8(h, l.gate.f8, big, nullptr, M, st);  // [M, 34816] = gate | up
        k_silu_mul_bf16(big, big + INTER, 2 * INTER, M, INTER, big2, st);
        linx8(big2, l.down.f8, x, x, M, st);
      }
    } else if (l.gate.fp4) {
      k_rmsnorm_fp4(x, l.ln2, M, l.gate.f4.gin, a4.q, a4.sf, st);
      a4.gin = l.gate.f4.gin;
      lin4(a4, l.gate.f4, big, nullptr, M, st);
      if (l.up.f4.gin != l.gate.f4.gin) {
        k_rmsnorm_fp4(x, l.ln2, M, l.up.f4.gin, a4b.q, a4b.sf, st);
        a4b.gin = l.up.f4.gin;
        lin4(a4b, l.up.f4, big2, nullptr, M, st);
      } else {
        lin4(a4, l.up.f4, big2, nullptr, M, st);
      }
      k_silu_mul_fp4(big, big2, INTER, M, l.down.f4.gin, a4.q, a4.sf, st);
      a4.gin = l.down.f4.gin;
      lin4(a4, l.down.f4, x, x, M, st);
    } else {
      k_rmsnorm_fp8(x, l.ln2, M, nullptr, a8.q, a8.scale, st);
      lin8(a8, l.gate.f8, big, nullptr, M, st);  // [M, 34816] = gate | up
      k_silu_mul_fp8(big, big + INTER, 2 * INTER, M, a8.q, a8.scale, st);
      lin8(a8, l.down.f8, x, x, M, st);
    }
    for (size_t c = 0; c < cap_layers.size(); c++)
      if (cap_layers[c] == i) k_capture(x, M, hcap, (int)cap_layers.size() * HID, (int)c, st);
  }
  if (nl) {
    k_gather_rows(x, d_lrows, nl, xl, st);
    k_rmsnorm_fp8(xl, fnorm, nl, g_exact ? h : nullptr, a8.q, a8.scale, st);
    if (exact_rows(nl)) linx8(h, lm_head, logits, nullptr, nl, st);
    else lin8(a8, lm_head, logits, nullptr, nl, st);
    k_argmax(logits, nl, d_argmax, st);
  }
  return nl;
}

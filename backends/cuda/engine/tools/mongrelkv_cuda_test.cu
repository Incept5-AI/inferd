// Live CUDA GPU hydration test for inferd's opt-in MongrelKV v1/v2 integration (FN Qwen4 MHSP & GL Muse-Glimmer MKKV).
// Exercises real cudaMalloc / cudaMemcpyAsync / cudaMemsetAsync / cudaStreamSynchronize against canonical <mongrelkv.h>.
// Build:
//   nvcc -std=c++17 -O2 -Isrc -isystem ../../../../mongrelkv/c tools/mongrelkv_cuda_test.cu -o build/mongrelkv_cuda_test
#define MONGRELKV_STATIC
#define MONGRELKV_IMPLEMENTATION
#include "../src/cuda_mongrelkv.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(c)                                                              \
  do {                                                                        \
    if (!(c)) {                                                               \
      fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c);   \
      std::exit(1);                                                           \
    }                                                                         \
  } while (false)

static std::vector<uint8_t> read_all(const std::filesystem::path &p) {
  std::ifstream in(p, std::ios::binary);
  CHECK(in.good());
  in.seekg(0, std::ios::end);
  auto sz = in.tellg();
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> b(static_cast<size_t>(sz));
  if (sz > 0) in.read(reinterpret_cast<char *>(b.data()), sz);
  return b;
}

int main(int argc, char **argv) {
  const std::filesystem::path conf =
      (argc > 1 && argv[1] && *argv[1])
          ? std::filesystem::path(argv[1])
          : (std::getenv("MONGRELKV_CONFORMANCE_DIR")
                 ? std::filesystem::path(std::getenv("MONGRELKV_CONFORMANCE_DIR"))
                 : std::filesystem::path("../../../../mongrelkv/conformance"));
  CHECK(std::filesystem::is_directory(conf));

  // ---- 0. Pure-CPU CUDA context-budget clamping regression test (accounts for hydrated prefix n_pos) ----
  {
    int mt = 4096;
    // Default max_tokens=4096 with eff_p=576 (n_pos=512 + suffix=64), block=1, max_ctx=4096 -> clamps to 3518!
    CHECK(cuda_mk_clamp_context_budget(/*eff_prompt=*/576, /*block=*/1, /*max_ctx=*/4096, mt));
    CHECK(mt == 3518);
    // max_context == max_ctx after server.cu clamp (4096 - 576 = 3520) still clamps cleanly to 3518!
    mt = 3520;
    CHECK(cuda_mk_clamp_context_budget(/*eff_prompt=*/576, /*block=*/1, /*max_ctx=*/4096, mt));
    CHECK(mt == 3518);
    // Tighter client max_tokens stays untouched!
    mt = 128;
    CHECK(cuda_mk_clamp_context_budget(/*eff_prompt=*/576, /*block=*/1, /*max_ctx=*/4096, mt));
    CHECK(mt == 128);
    // When eff_prompt leaves < 1 token after (block + 1) margin, reject cleanly!
    mt = 16;
    CHECK(!cuda_mk_clamp_context_budget(/*eff_prompt=*/4094, /*block=*/1, /*max_ctx=*/4096, mt));
    CHECK(!cuda_mk_clamp_context_budget(/*eff_prompt=*/4096, /*block=*/1, /*max_ctx=*/4096, mt));
  }

  int dev_count = 0;
  CHECK(cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0);
  cudaStream_t st = nullptr;
  CHECK(cudaStreamCreate(&st) == cudaSuccess);

  inferd::cuda_mk::Policy pol;
  pol.allowed_dirs.push_back(conf);

  // ---- 1. Live FN (Qwen4/Flash-Next) GPU MHSP v2 hydration test ----
  {
    const std::string rel = "positive/mhsp_v2_int8_g32.mhsp";
    const auto raw = read_all(conf / rel);
    mk_mhsp_page_t ref{};
    CHECK(mk_mhsp_decode(raw.data(), raw.size(), &ref) == MK_OK);
    const auto &h = ref.header;

    inferd::cuda_mk::FnGpuTarget tgt;
    tgt.n_layers = static_cast<int>(h.n_layers);
    tgt.hidden = static_cast<int>(h.hidden);
    tgt.vocab = static_cast<int>(h.vocab);
    tgt.page_tokens = 16;
    tgt.max_ctx = 4096;
    tgt.att_kvh = static_cast<int>(h.n_kv_heads);
    tgt.att_d = static_cast<int>(h.head_dim);
    tgt.idx_d = static_cast<int>(h.idx_hd);
    tgt.qsa_ratio = static_cast<int>(h.idx_kpool);
    tgt.hc = static_cast<int>(h.hc);
    tgt.ple_conv_k = static_cast<int>(h.ple_conv_k);
    tgt.ple_ngram = static_cast<int>(h.ple_ngram);
    tgt.ple_hist = static_cast<int>((h.ple_conv_k - 1u) * h.ple_ngram);
    tgt.ple_index = static_cast<int>(h.ple_index);
    tgt.gdn_nk = static_cast<int>(h.gdn_nk);
    tgt.gdn_nv = static_cast<int>(h.gdn_nv);
    tgt.gdn_dk = static_cast<int>(h.gdn_dk);
    tgt.gdn_dv = static_cast<int>(h.gdn_dv);
    tgt.gdn_dconv = static_cast<int>(h.gdn_dconv);
    tgt.full_attn_interval = 2;
    tgt.qsa_layers = {0}; // 2-layer conformance fixture: L0=QSA, L1=GDN
    tgt.kv8 = false;
    tgt.state_dtype = 0;
    tgt.has_mtp = false;
    tgt.st = st;

    const size_t n_pages = 2u;
    const size_t kv_bytes = n_pages * h.n_kv_heads * tgt.page_tokens * h.head_dim * 2u;
    const size_t idx_bytes = n_pages * tgt.page_tokens * h.idx_hd * 2u;
    const size_t cbk_bytes = n_pages * (tgt.page_tokens / h.idx_kpool) * h.idx_hd * 2u;
    const size_t gdn_conv_dim = size_t{2} * h.gdn_nk * h.gdn_dk + size_t{h.gdn_nv} * h.gdn_dv;
    const size_t gdn_s_bytes = size_t{h.gdn_nv} * h.gdn_dk * h.gdn_dv * 4u;
    const size_t gdn_c_bytes = size_t{3} * gdn_conv_dim * 2u;
    const size_t ple_bytes = static_cast<size_t>(tgt.ple_hist) * h.hc * h.hidden * 2u;
    const size_t mtp_prev_bytes = size_t{h.hc} * h.hidden * 2u;

    void *d_kc = nullptr, *d_vc = nullptr, *d_idx = nullptr, *d_cbk = nullptr;
    void *d_mtp_kc = nullptr, *d_mtp_vc = nullptr, *d_mtp_idx = nullptr, *d_mtp_cbk = nullptr, *d_mtp_prev = nullptr;
    void *d_gs = nullptr, *d_cs = nullptr, *d_ple = nullptr;
    CHECK(cudaMalloc(&d_kc, kv_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_vc, kv_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_idx, idx_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_cbk, cbk_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_mtp_kc, kv_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_mtp_vc, kv_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_mtp_idx, idx_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_mtp_cbk, cbk_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_mtp_prev, 2u * mtp_prev_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_gs, 2u * gdn_s_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_cs, 2u * gdn_c_bytes) == cudaSuccess);
    CHECK(cudaMalloc(&d_ple, 2u * ple_bytes) == cudaSuccess);
    CHECK(cudaMemset(d_kc, 0x5A, kv_bytes) == cudaSuccess);
    CHECK(cudaMemset(d_mtp_kc, 0x5A, kv_bytes) == cudaSuccess);
    CHECK(cudaMemset(d_mtp_vc, 0x5A, kv_bytes) == cudaSuccess);
    CHECK(cudaMemset(d_mtp_idx, 0x5A, idx_bytes) == cudaSuccess);
    CHECK(cudaMemset(d_mtp_cbk, 0x5A, cbk_bytes) == cudaSuccess);
    CHECK(cudaMemset(d_mtp_prev, 0x5A, 2u * mtp_prev_bytes) == cudaSuccess);
    CHECK(cudaMemset(d_gs, 0x5A, 2u * gdn_s_bytes) == cudaSuccess);

    tgt.has_mtp = true;
    tgt.kc = {d_kc, d_mtp_kc};
    tgt.vc = {d_vc, d_mtp_vc};
    tgt.idxk = {d_idx, d_mtp_idx};
    tgt.cbk = {d_cbk, d_mtp_cbk};
    tgt.gstate = {d_gs};
    tgt.cstate = {d_cs};
    tgt.ple_cs = d_ple;
    tgt.mtp_prev = d_mtp_prev;

    // Derive canonical §5 isolation salt for the conformance MHSP blob.
    uint8_t mhsp_dig[MK_SHA256_BYTES];
    mk_sha256(raw.data(), raw.size(), mhsp_dig);
    char mhsp_sha[MK_SHA256_HEX_LEN + 1u];
    mk_hex_encode(mhsp_dig, MK_SHA256_BYTES, mhsp_sha);
    const char *mhsp_shas[1] = {mhsp_sha};
    char mhsp_salt_buf[MK_CACHE_SALT_BUF_LEN];
    CHECK(mk_derive_cache_salt("", 0u, nullptr, nullptr, mhsp_shas, 1u, mhsp_salt_buf) == MK_OK);
    const std::string mhsp_salt(mhsp_salt_buf);

    CudaMongrelKvPageSpec sp;
    sp.path = rel;
    int end_pos = 0;
    std::vector<int> toks;
    int ple_t[2] = {0, 0};
    std::vector<uint16_t> mtp_h;
    std::string err;

    // Verify empty / malformed salt fails closed (P1-3)!
    CHECK(!inferd::cuda_mk::hydrate_fn_gpu(pol, tgt, 1, {1}, {sp}, "", "", end_pos, toks, ple_t, mtp_h, err));
    CHECK(err.find("mongrel_kv_security_error") != std::string::npos);
    CHECK(!inferd::cuda_mk::hydrate_fn_gpu(pol, tgt, 1, {1}, {sp}, "", "bogus", end_pos, toks, ple_t, mtp_h, err));
    CHECK(err.find("mongrel_kv_security_error") != std::string::npos);

    // Verify kv8=true and state_dtype=1 fail closed!
    {
      auto t_bad = tgt;
      t_bad.kv8 = true;
      CHECK(!inferd::cuda_mk::hydrate_fn_gpu(pol, t_bad, 1, {1}, {sp}, "", mhsp_salt, end_pos, toks, ple_t, mtp_h, err));
      CHECK(err.find("unsupported_mongrel_kv_runtime") != std::string::npos);
      t_bad.kv8 = false;
      t_bad.state_dtype = 1;
      CHECK(!inferd::cuda_mk::hydrate_fn_gpu(pol, t_bad, 1, {1}, {sp}, "", mhsp_salt, end_pos, toks, ple_t, mtp_h, err));
      CHECK(err.find("unsupported_mongrel_kv_runtime") != std::string::npos);
      // Verify mismatched PLE conv geometry fails closed!
      t_bad.state_dtype = 0;
      t_bad.ple_conv_k = static_cast<int>(h.ple_conv_k) + 1;
      CHECK(!inferd::cuda_mk::hydrate_fn_gpu(pol, t_bad, 1, {1}, {sp}, "", mhsp_salt, end_pos, toks, ple_t, mtp_h, err));
      CHECK(err.find("unsupported_mongrel_kv_architecture") != std::string::npos);
      t_bad.ple_conv_k = static_cast<int>(h.ple_conv_k);
      t_bad.ple_hist = tgt.ple_hist + 1;
      CHECK(!inferd::cuda_mk::hydrate_fn_gpu(pol, t_bad, 1, {1}, {sp}, "", mhsp_salt, end_pos, toks, ple_t, mtp_h, err));
      CHECK(err.find("unsupported_mongrel_kv_architecture") != std::string::npos);
    }

    // Real GPU upload into slot=1, physical page=1 (cold miss -> 1 pinned H2D slab + GPU cache store)!
    inferd::cuda_mk::clear_gpu_hydrated_cache();
    inferd::cuda_mk::reset_gpu_hydrated_cache_stats();
    CHECK(inferd::cuda_mk::hydrate_fn_gpu(pol, tgt, /*slot=*/1, /*pages=*/{1}, {sp}, "", mhsp_salt,
                                          end_pos, toks, ple_t, mtp_h, err));
    CHECK(end_pos == static_cast<int>(ref.envelope.n_pos));
    CHECK(toks.size() == ref.tok_hist_len);
    {
      auto st_fn1 = inferd::cuda_mk::gpu_hydrated_cache_stats();
      CHECK(st_fn1.misses == 1u && st_fn1.hits == 0u && st_fn1.pinned_h2d_slabs == 1u && st_fn1.entries == 1u);
    }

    // Warm FN MHSP GPU cache hit into slot=0, physical page=0 (pure D2D, zero extra H2D slabs)!
    {
      int end_pos2 = 0;
      std::vector<int> toks2;
      int ple_t2[2] = {0, 0};
      std::vector<uint16_t> mtp_h2;
      CHECK(inferd::cuda_mk::hydrate_fn_gpu(pol, tgt, /*slot=*/0, /*pages=*/{0}, {sp}, "", mhsp_salt,
                                            end_pos2, toks2, ple_t2, mtp_h2, err));
      CHECK(end_pos2 == end_pos && toks2 == toks);
      CHECK(ple_t2[0] == ple_t[0] && ple_t2[1] == ple_t[1] && mtp_h2 == mtp_h);
      auto st_fn2 = inferd::cuda_mk::gpu_hydrated_cache_stats();
      CHECK(st_fn2.misses == 1u && st_fn2.hits == 1u && st_fn2.pinned_h2d_slabs == 1u && st_fn2.d2d_hydrations == 1u);
      // Verify bit-exact parity between cold slot=1/page=1 and warm D2D slot=0/page=0!
      std::vector<uint8_t> k_p0(kv_bytes / n_pages), k_p1(kv_bytes / n_pages);
      CHECK(cudaMemcpy(k_p0.data(), d_kc, k_p0.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(k_p1.data(), static_cast<uint8_t *>(d_kc) + k_p1.size(), k_p1.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(k_p0 == k_p1);
      std::vector<uint8_t> g_s0(gdn_s_bytes), g_s1(gdn_s_bytes);
      CHECK(cudaMemcpy(g_s0.data(), d_gs, g_s0.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(g_s1.data(), static_cast<uint8_t *>(d_gs) + g_s1.size(), g_s1.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(g_s0 == g_s1);
    }

    // Identify GDN & QSA layer rows in ref (L0=QSA, L1=GDN in conformance fixture).
    size_t ref_qsa_i = ref.n_layer_rows, ref_gdn_i = ref.n_layer_rows;
    for (size_t i = 0; i < ref.n_layer_rows; ++i) {
      if (ref.layers[i].row.layer_type == MK_MHSP_LAYER_TYPE_QSA) ref_qsa_i = i;
      if (ref.layers[i].row.layer_type == MK_MHSP_LAYER_TYPE_GDN) ref_gdn_i = i;
    }
    CHECK(ref_qsa_i < ref.n_layer_rows && ref_gdn_i < ref.n_layer_rows);

    // Read back GPU GDN FP32 state for slot 1 and verify EXACT [NV, DV, DK] -> [NV, DK, DV] transpose!
    std::vector<float> h_gs(gdn_s_bytes / 4u, 0.0f);
    CHECK(cudaMemcpy(h_gs.data(), static_cast<uint8_t *>(d_gs) + gdn_s_bytes, gdn_s_bytes,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    size_t asym_hits = 0u;
    for (uint32_t hi = 0; hi < h.gdn_nv; ++hi) {
      for (uint32_t vi = 0; vi < h.gdn_dv; ++vi) {
        for (uint32_t ki = 0; ki < h.gdn_dk; ++ki) {
          const float want = ref.layers[ref_gdn_i].gdn_state[(size_t{hi} * h.gdn_dv + vi) * h.gdn_dk + ki];
          const float got = h_gs[(size_t{hi} * h.gdn_dk + ki) * h.gdn_dv + vi];
          CHECK(std::memcmp(&got, &want, sizeof(float)) == 0);
          if (vi != ki && ref.layers[ref_gdn_i].gdn_state[(size_t{hi} * h.gdn_dv + ki) * h.gdn_dk + vi] != want) {
            ++asym_hits;
          }
        }
      }
    }
    CHECK(asym_hits > 0u);

    // Verify unused MTP KV page 1 was zeroed (0x5A prior-tenant poison erased, P0-2), and mtp_prev matches last_h_nextn (or 0)!
    std::vector<uint8_t> h_mtp_k(kv_bytes / n_pages, 0xFF);
    CHECK(cudaMemcpy(h_mtp_k.data(), static_cast<uint8_t *>(d_mtp_kc) + kv_bytes / n_pages, h_mtp_k.size(),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    for (uint8_t b : h_mtp_k) CHECK(b == 0u);
    std::vector<uint16_t> h_mtp_p(mtp_prev_bytes / 2u, 0xFFFFu);
    CHECK(cudaMemcpy(h_mtp_p.data(), static_cast<uint8_t *>(d_mtp_prev) + mtp_prev_bytes, mtp_prev_bytes,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    if (h.has_mtp && ref.last_h_nextn && ref.last_h_nextn_len == h_mtp_p.size()) {
      for (size_t i = 0; i < h_mtp_p.size(); ++i) {
        uint16_t exp_b = 0u;
        CHECK(mk_f32_to_bf16_finite(ref.last_h_nextn[i], &exp_b) == MK_OK);
        CHECK(h_mtp_p[i] == exp_b);
      }
    } else {
      for (uint16_t b : h_mtp_p) CHECK(b == 0u);
    }

    // Read back GPU QSA K page 1 and verify exact BF16 match against dequantized MHSP!
    const size_t qsa_n = size_t{ref.envelope.n_pos} * h.n_kv_heads * h.head_dim;
    std::vector<float> ref_k(qsa_n);
    CHECK(mk_hybrid_kv_dequantize(ref.layers[ref_qsa_i].k_bytes, ref.layers[ref_qsa_i].kv_bytes_len, h.kv_type,
                                  ref.envelope.n_pos, h.n_kv_heads, h.head_dim, ref_k.data(), qsa_n) == MK_OK);
    const size_t pg_elems = size_t{h.n_kv_heads} * tgt.page_tokens * h.head_dim;
    std::vector<uint16_t> h_kc(pg_elems, 0u);
    CHECK(cudaMemcpy(h_kc.data(), static_cast<uint8_t *>(d_kc) + pg_elems * 2u, pg_elems * 2u,
                     cudaMemcpyDeviceToHost) == cudaSuccess);
    for (uint32_t t = 0; t < ref.envelope.n_pos; ++t) {
      for (uint32_t kh = 0; kh < h.n_kv_heads; ++kh) {
        for (uint32_t d = 0; d < h.head_dim; ++d) {
          uint16_t exp_b = 0u;
          CHECK(mk_f32_to_bf16_finite(ref_k[(size_t{t} * h.n_kv_heads + kh) * h.head_dim + d], &exp_b) == MK_OK);
          CHECK(h_kc[(size_t{kh} * tgt.page_tokens + t) * h.head_dim + d] == exp_b);
        }
      }
    }

    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_idx); cudaFree(d_cbk);
    cudaFree(d_mtp_kc); cudaFree(d_mtp_vc); cudaFree(d_mtp_idx); cudaFree(d_mtp_cbk); cudaFree(d_mtp_prev);
    cudaFree(d_gs); cudaFree(d_cs); cudaFree(d_ple);

    // 1b. Non-square asymmetric GDN [NV=2, DV=16, DK=8] -> [NV=2, DK=8, DV=16] live GPU transpose test!
    {
      std::string tmpl = (std::filesystem::temp_directory_path() / "inferd_fn_asym_XXXXXX").string();
      std::vector<char> tbuf(tmpl.begin(), tmpl.end()); tbuf.push_back('\0');
      char *td = ::mkdtemp(tbuf.data());
      CHECK(td != nullptr);
      const std::filesystem::path atmp(td);

      mk_mhsp_page_t apg = ref;
      apg.envelope.version = 1u;
      apg.envelope.flags = 0u;
      apg.header.gdn_nv = 2u;
      apg.header.gdn_dk = 8u;
      apg.header.gdn_dv = 16u;
      apg.header.has_mtp = 0u;
      const size_t a_conv_dim = size_t{2} * apg.header.gdn_nk * apg.header.gdn_dk + size_t{apg.header.gdn_nv} * apg.header.gdn_dv;
      std::vector<float> a_gdn_s(size_t{2} * 16u * 8u);
      for (size_t hi = 0; hi < 2u; ++hi)
        for (size_t vi = 0; vi < 16u; ++vi)
          for (size_t ki = 0; ki < 8u; ++ki)
            a_gdn_s[(hi * 16u + vi) * 8u + ki] = static_cast<float>(hi * 1000u + vi * 16u + ki) * 0.125f;
      std::vector<float> a_gdn_c(size_t{3} * a_conv_dim, 0.25f);
      std::vector<mk_mhsp_layer_t> alayers;
      for (size_t li = 0; li < ref.n_layer_rows; ++li) {
        if (ref.layers[li].row.layer_type != MK_MHSP_LAYER_TYPE_MTP) alayers.push_back(ref.layers[li]);
      }
      for (auto &al : alayers) {
        if (al.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
          al.gdn_state = a_gdn_s.data();
          al.gdn_state_len = a_gdn_s.size();
          al.gdn_conv_state = a_gdn_c.data();
          al.gdn_conv_len = a_gdn_c.size();
        }
      }
      apg.layers = alayers.data();
      apg.n_layer_rows = alayers.size();

      uint8_t *ab = nullptr;
      size_t alen = 0u;
      CHECK(mk_mhsp_encode(&apg, MK_RECURRENT_FP32, &ab, &alen) == MK_OK);
      std::ofstream aout(atmp / "asym.mhsp", std::ios::binary);
      aout.write(reinterpret_cast<const char *>(ab), static_cast<std::streamsize>(alen));
      aout.close();

      uint8_t adig[MK_SHA256_BYTES];
      mk_sha256(ab, alen, adig);
      std::free(ab);
      char asha[MK_SHA256_HEX_LEN + 1u];
      mk_hex_encode(adig, MK_SHA256_BYTES, asha);
      const char *ashas[1] = {asha};
      char asalt[MK_CACHE_SALT_BUF_LEN];
      CHECK(mk_derive_cache_salt("", 0u, nullptr, nullptr, ashas, 1u, asalt) == MK_OK);

      inferd::cuda_mk::Policy apol;
      apol.allowed_dirs.push_back(atmp);
      inferd::cuda_mk::FnGpuTarget atgt = tgt;
      atgt.has_mtp = true;
      atgt.gdn_nv = 2; atgt.gdn_dk = 8; atgt.gdn_dv = 16;
      void *ak = nullptr, *av = nullptr, *ai = nullptr, *ac = nullptr, *ags = nullptr, *acs = nullptr, *aple = nullptr;
      void *amk = nullptr, *amv = nullptr, *ami = nullptr, *amc = nullptr, *amp = nullptr;
      CHECK(cudaMalloc(&ak, kv_bytes) == cudaSuccess);
      CHECK(cudaMalloc(&av, kv_bytes) == cudaSuccess);
      CHECK(cudaMalloc(&ai, idx_bytes) == cudaSuccess);
      CHECK(cudaMalloc(&ac, cbk_bytes) == cudaSuccess);
      CHECK(cudaMalloc(&amk, kv_bytes) == cudaSuccess);
      CHECK(cudaMalloc(&amv, kv_bytes) == cudaSuccess);
      CHECK(cudaMalloc(&ami, idx_bytes) == cudaSuccess);
      CHECK(cudaMalloc(&amc, cbk_bytes) == cudaSuccess);
      CHECK(cudaMalloc(&amp, mtp_prev_bytes) == cudaSuccess);
      CHECK(cudaMemset(amk, 0x5A, kv_bytes) == cudaSuccess);
      CHECK(cudaMemset(amp, 0x5A, mtp_prev_bytes) == cudaSuccess);
      CHECK(cudaMalloc(&ags, a_gdn_s.size() * 4u) == cudaSuccess);
      CHECK(cudaMalloc(&acs, a_gdn_c.size() * 2u) == cudaSuccess);
      CHECK(cudaMalloc(&aple, ple_bytes) == cudaSuccess);
      atgt.kc = {ak, amk}; atgt.vc = {av, amv}; atgt.idxk = {ai, ami}; atgt.cbk = {ac, amc};
      atgt.gstate = {ags}; atgt.cstate = {acs}; atgt.ple_cs = aple; atgt.mtp_prev = amp;
      CudaMongrelKvPageSpec asp; asp.path = "asym.mhsp";
      CHECK(inferd::cuda_mk::hydrate_fn_gpu(apol, atgt, 0, {0}, {asp}, "", asalt, end_pos, toks, ple_t, mtp_h, err));
      std::vector<float> got_a(a_gdn_s.size(), -1.0f);
      CHECK(cudaMemcpy(got_a.data(), ags, a_gdn_s.size() * 4u, cudaMemcpyDeviceToHost) == cudaSuccess);
      for (size_t hi = 0; hi < 2u; ++hi)
        for (size_t ki = 0; ki < 8u; ++ki)
          for (size_t vi = 0; vi < 16u; ++vi)
            CHECK(got_a[(hi * 8u + ki) * 16u + vi] == a_gdn_s[(hi * 16u + vi) * 8u + ki]);
      // Verify 0x5A prior-tenant poison in mtp_prev and mtp_kc page 0 was completely zeroed when page lacks MTP (P0-2)!
      std::vector<uint8_t> z_amp(mtp_prev_bytes, 0xFF);
      CHECK(cudaMemcpy(z_amp.data(), amp, mtp_prev_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
      for (uint8_t b : z_amp) CHECK(b == 0u);
      std::vector<uint8_t> z_amk(kv_bytes / n_pages, 0xFF);
      CHECK(cudaMemcpy(z_amk.data(), amk, z_amk.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
      for (uint8_t b : z_amk) CHECK(b == 0u);
      cudaFree(ak); cudaFree(av); cudaFree(ai); cudaFree(ac);
      cudaFree(amk); cudaFree(amv); cudaFree(ami); cudaFree(amc); cudaFree(amp);
      cudaFree(ags); cudaFree(acs); cudaFree(aple);
      std::error_code ec;
      std::filesystem::remove_all(atmp, ec);
    }

    mk_mhsp_page_free(&ref);
  }

  // ---- 2. Live GL (paged global + SWA ring) GPU MKKV v2 mixed-quant hydration test ----
  {
    const std::string rel = "positive/mkkv_v2_mixed_l23q8_restq4.mkkv";
    const auto raw = read_all(conf / rel);
    mk_mkkv_page_t ref{};
    CHECK(mk_mkkv_parse(raw.data(), raw.size(), 1, &ref) == MK_OK);
    const uint32_t n_tok = ref.n_tokens, hkv = ref.n_kv_heads, dh = ref.layers[0].head_dim;
    const size_t kvc = static_cast<size_t>(hkv) * static_cast<size_t>(dh);
    const size_t nelems = static_cast<size_t>(n_tok) * kvc;
    std::vector<float> ref_k0(nelems), ref_v0(nelems);
    CHECK(mk_mkkv_dequantize_layer(&ref, 0u, ref_k0.data(), ref_v0.data(), nelems) == MK_OK);
    std::vector<uint16_t> k_bf(nelems);
    for (size_t i = 0; i < nelems; ++i) CHECK(mk_f32_to_bf16_finite(ref_k0[i], &k_bf[i]) == MK_OK);

    // 2a. Verify 52-layer Muse-Glimmer target rejects 24-layer Bolt MKKV page cleanly (unsupported_mongrel_kv_architecture)!
    {
      inferd::cuda_mk::GlGpuTarget gl52;
      gl52.n_layers = 52; gl52.hkv = 2; gl52.dh = 128; gl52.kpage = 16; gl52.max_ctx = 4096;
      gl52.sidx.assign(52, -1);
      int ns = 0;
      for (int l = 0; l < 52; ++l) if ((l + 1) % 4 != 0) gl52.sidx[l] = ns++;
      CudaMongrelKvPageSpec sp;
      sp.path = rel;
      int ep = 0, smin = 0;
      std::vector<int> toks;
      std::string err;
      CHECK(!inferd::cuda_mk::hydrate_gl_gpu(pol, gl52, 0, {0}, {sp}, "", "", ep, toks, smin, err));
      CHECK(err.find("unsupported_mongrel_kv_architecture") != std::string::npos);
    }

    // 2b. Verify live GPU upload into matching 24L paged-global + 20 SWA ring target using official MKKV v2 mixed-quant fixture!
    inferd::cuda_mk::GlGpuTarget gt;
    gt.n_layers = 24;
    gt.hkv = static_cast<int>(hkv);
    gt.dh = static_cast<int>(dh);
    gt.kpage = 16;
    gt.max_ctx = 4096;
    gt.max_slots = 1;
    gt.ring_cap = 32;
    gt.max_rows = 16;
    gt.st = st;
    gt.kc.assign(24, nullptr);
    gt.vc.assign(24, nullptr);
    gt.sidx.assign(24, -1);

    const size_t pg_bytes = static_cast<size_t>(gt.kpage) * kvc * 2u;
    const size_t ring_app = (static_cast<size_t>(gt.max_slots) * static_cast<size_t>(gt.ring_cap) + static_cast<size_t>(gt.max_rows)) * kvc * 2u;
    CHECK(cudaMalloc(&gt.ringk, 20u * ring_app) == cudaSuccess);
    CHECK(cudaMalloc(&gt.ringv, 20u * ring_app) == cudaSuccess);
    // Poison SWA ring with 0x7E so we prove hydrate_gl_gpu zeroes all 20 SWA layers!
    CHECK(cudaMemset(gt.ringk, 0x7E, 20u * ring_app) == cudaSuccess);
    CHECK(cudaMemset(gt.ringv, 0x7E, 20u * ring_app) == cudaSuccess);

    int ns = 0;
    for (int l = 0; l < 24; ++l) {
      if (mk_mkkv_is_global_layer(static_cast<uint16_t>(l))) {
        CHECK(cudaMalloc(&gt.kc[l], pg_bytes) == cudaSuccess);
        CHECK(cudaMalloc(&gt.vc[l], pg_bytes) == cudaSuccess);
        CHECK(cudaMemset(gt.kc[l], 0x5A, pg_bytes) == cudaSuccess);
      } else {
        gt.sidx[l] = ns++;
      }
    }

    uint8_t mkkv_dig[MK_SHA256_BYTES];
    mk_sha256(raw.data(), raw.size(), mkkv_dig);
    char mkkv_sha[MK_SHA256_HEX_LEN + 1u];
    mk_hex_encode(mkkv_dig, MK_SHA256_BYTES, mkkv_sha);
    const char *mkkv_shas[1] = {mkkv_sha};
    char mkkv_salt_buf[MK_CACHE_SALT_BUF_LEN];
    CHECK(mk_derive_cache_salt("", 0u, nullptr, nullptr, mkkv_shas, 1u, mkkv_salt_buf) == MK_OK);
    const std::string mkkv_salt(mkkv_salt_buf);

    CudaMongrelKvPageSpec sp;
    sp.path = rel;
    int end_pos = 0, swa_min_pos = -1;
    std::vector<int> toks;
    std::string err;
    // Empty salt must fail closed (P1-3)!
    CHECK(!inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 0, {0}, {sp}, "", "", end_pos, toks, swa_min_pos, err));
    CHECK(err.find("mongrel_kv_security_error") != std::string::npos);
    // Non-zero pos_offset must fail closed (prevents unprefilled [0..pos_offset) global zero-slot dilution)!
    {
      auto sp_bad = sp;
      sp_bad.has_pos_offset = true;
      sp_bad.pos_offset = 4u;
      CHECK(!inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 0, {0}, {sp_bad}, "", mkkv_salt, end_pos, toks, swa_min_pos, err));
      CHECK(err.find("pos_offset == 0") != std::string::npos);
    }
    CHECK(inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 0, {0}, {sp}, "", mkkv_salt, end_pos, toks, swa_min_pos, err));
    CHECK(end_pos == static_cast<int>(n_tok));
    CHECK(swa_min_pos == static_cast<int>(n_tok)); // sparse global-only -> SWA kernels skip [0..n_tok) zero slots!

    // Read back global layer 5 K and verify bit-exact BF16 upload + zeroed tail!
    std::vector<uint16_t> h_g5(gt.kpage * kvc, 0u);
    CHECK(cudaMemcpy(h_g5.data(), gt.kc[5], pg_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(h_g5.data(), k_bf.data(), nelems * 2u) == 0);
    for (size_t i = nelems; i < h_g5.size(); ++i) CHECK(h_g5[i] == 0u);

    // Read back sliding layer 0 ringk and verify 0x7E poison was completely zeroed!
    std::vector<uint8_t> h_r0(static_cast<size_t>(gt.ring_cap) * kvc * 2u, 0xFF);
    CHECK(cudaMemcpy(h_r0.data(), gt.ringk, h_r0.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (uint8_t b : h_r0) CHECK(b == 0u);

    // Pass 2: expired manifest fails closed by default & conflicting request expected_base_fingerprint fails closed!
    {
      const auto tmp_dir = std::filesystem::temp_directory_path() / ("inferd_cuda_mk_p2_" + std::to_string(::getpid()));
      std::filesystem::remove_all(tmp_dir);
      std::filesystem::create_directories(tmp_dir);
      const std::string p_name = "win.mkkv";
      {
        std::ofstream ofs(tmp_dir / p_name, std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
      }
      const std::string raw_txt = "cuda-pass2-raw";
      {
        std::ofstream ofs(tmp_dir / (p_name + ".raw"), std::ios::binary);
        ofs.write(raw_txt.data(), static_cast<std::streamsize>(raw_txt.size()));
      }
      uint8_t rdig[MK_SHA256_BYTES], cdig[MK_SHA256_BYTES];
      mk_sha256(reinterpret_cast<const uint8_t *>(raw_txt.data()), raw_txt.size(), rdig);
      CHECK(mk_combined_page_checksum(reinterpret_cast<const uint8_t *>(raw_txt.data()), raw_txt.size(),
                                      raw.data(), raw.size(), cdig) == MK_OK);
      char rhex[MK_SHA256_HEX_LEN + 1u], chex[MK_SHA256_HEX_LEN + 1u];
      mk_hex_encode(rdig, MK_SHA256_BYTES, rhex);
      mk_hex_encode(cdig, MK_SHA256_BYTES, chex);
      const std::string fp_a(64, 'a'), fp_b(64, 'b');
      auto write_man = [&](const char *vf, const char *vt) {
        const std::string js =
            std::string(R"({"memory_id":1,"revision_id":1,"parent_id":null,"lineage_id":1,"principal_scope":[1,1],)") +
            R"("policy_generation":1,"transaction_generation":1,"valid_from_ts":)" + vf + R"(,"valid_to_ts":)" + vt +
            R"(,"content_hash":")" + rhex + R"(","source_byte_ranges":[[0,)" + std::to_string(raw_txt.size()) +
            R"(]],"tokenizer_fingerprint":"tok","token_ids":[1,2,3,4],"byte_token_map":[[0,0]],"embedder_fingerprint":"none",)" +
            R"("representation_kind":"mongrel_kv","model_fingerprint":"mod","adapter_fingerprint":null,"layer_set":[5,11,17,23],)" +
            R"("shape":[4,4,2],"dtype":"mixed_v2","quantization":"mixed_v2","position_contract":"rope_delta",)" +
            R"("payload_reference":"win.mkkv","checksum":")" + chex +
            R"(","enable_thinking":false,"captured_token_origin":0,"base_fingerprint":{"schema":"mindfall.base_vo_fingerprint.v1","vo_basis_sha256":")" +
            fp_a + R"("}})";
        std::ofstream ofs(tmp_dir / (p_name + ".manifest.json"), std::ios::binary);
        ofs.write(js.data(), static_cast<std::streamsize>(js.size()));
      };

      inferd::cuda_mk::Policy p2_pol;
      p2_pol.allowed_dirs.push_back(tmp_dir);
      p2_pol.expected_base_fingerprint = fp_a;
      CudaMongrelKvPageSpec p2_sp;
      p2_sp.path = p_name;
      inferd::cuda_mk::VerifiedBundle vb;

      // Expired manifest rejected by default!
      write_man("1", "2");
      CHECK(!inferd::cuda_mk::load_and_verify_bundle(p2_pol, p2_sp, false, "", vb, err));
      CHECK(err.find("mongrel_kv_security_error") != std::string::npos);

      // Unbounded valid_to_ts=0 passes with auto-discovered win.mkkv.raw, unless request base_fp conflicts!
      write_man("1", "0");
      CHECK(inferd::cuda_mk::load_and_verify_bundle(p2_pol, p2_sp, false, "", vb, err));
      p2_sp.expected_base_fingerprint = fp_b;
      CHECK(!inferd::cuda_mk::load_and_verify_bundle(p2_pol, p2_sp, false, "", vb, err));
      CHECK(err.find("disagrees") != std::string::npos);

      std::filesystem::remove_all(tmp_dir);
    }

    for (int l = 0; l < 24; ++l) {
      if (gt.sidx[l] < 0) { cudaFree(gt.kc[l]); cudaFree(gt.vc[l]); }
    }
    cudaFree(gt.ringk);
    cudaFree(gt.ringv);
    mk_mkkv_page_free(&ref);
  }

  // ---- 3. Multi-page coalesced & non-contiguous physical page run GPU parity test (GL MKKV v2 + SWA) ----
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / ("inferd_cuda_mk_coalesce_" + std::to_string(::getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    const uint32_t n_tok = 40u; // 3 physical pages at kpage=16 (16 + 16 + 8 tokens)
    const uint16_t hkv = 2u, dh = 256u;
    const size_t kvc = size_t{hkv} * dh;
    const size_t ne = size_t{n_tok} * kvc;
    std::vector<std::vector<float>> f_k(24), f_v(24);
    std::vector<mk_mkkv_layer_input_t> finp(24);
    for (int l = 0; l < 24; ++l) {
      const bool glob = mk_mkkv_is_global_layer(static_cast<uint16_t>(l)) != 0;
      f_k[l].resize(ne);
      f_v[l].resize(ne);
      for (size_t i = 0; i < ne; ++i) {
        f_k[l][i] = static_cast<float>(static_cast<int>((i + static_cast<size_t>(l) * 13u) % 31) - 15) * 0.125f;
        f_v[l][i] = static_cast<float>(static_cast<int>((i + static_cast<size_t>(l) * 9u) % 23) - 11) * 0.125f;
      }
      mk_mkkv_quant_t q = (l == 23) ? MK_MKKV_QUANT_INT8_G32 : (glob ? MK_MKKV_QUANT_BF16 : MK_MKKV_QUANT_INT4_G32);
      finp[l] = mk_mkkv_layer_input_t{static_cast<uint16_t>(l), dh, static_cast<uint8_t>(glob ? 1 : 0), q,
                                      f_k[l].data(), f_v[l].data()};
    }
    uint8_t *enc = nullptr;
    size_t enc_len = 0;
    CHECK(mk_mkkv_encode_v2(MK_SCOPE_FULL_0_23, n_tok, hkv, finp.data(), 24u, 0, &enc, &enc_len) == MK_OK);
    {
      std::ofstream ofs(tmp_dir / "mp40.mkkv", std::ios::binary);
      ofs.write(reinterpret_cast<const char *>(enc), static_cast<std::streamsize>(enc_len));
    }
    mk_mkkv_page_t ref{};
    CHECK(mk_mkkv_parse(enc, enc_len, 0, &ref) == MK_OK);

    uint8_t dig[MK_SHA256_BYTES];
    mk_sha256(enc, enc_len, dig);
    char sha_hex[MK_SHA256_HEX_LEN + 1u];
    mk_hex_encode(dig, MK_SHA256_BYTES, sha_hex);
    const uint32_t exp_crc = mk_crc32(enc, enc_len);
    const char *shas[1] = {sha_hex};
    char salt_buf[MK_CACHE_SALT_BUF_LEN];
    CHECK(mk_derive_cache_salt("t-mp", 0u, nullptr, nullptr, shas, 1u, salt_buf) == MK_OK);

    inferd::cuda_mk::Policy mpol;
    mpol.allowed_dirs.push_back(tmp_dir);

    inferd::cuda_mk::GlGpuTarget gt;
    gt.n_layers = 24;
    gt.hkv = hkv;
    gt.dh = dh;
    gt.kpage = 16;
    gt.max_ctx = 4096;
    gt.max_slots = 1;
    gt.ring_cap = 32; // n_tok=40 wraps around ring_cap=32 (only last 32 tokens live in ring!)
    gt.max_rows = 16;
    gt.st = st;
    gt.kc.assign(24, nullptr);
    gt.vc.assign(24, nullptr);
    gt.sidx.assign(24, -1);

    const int n_phys = 4; // physical pages 0..3; assign non-contiguous + coalesced run {2, 0, 1}!
    const size_t pg_bytes = static_cast<size_t>(gt.kpage) * kvc * 2u;
    const size_t ring_app =
        (static_cast<size_t>(gt.max_slots) * static_cast<size_t>(gt.ring_cap) + static_cast<size_t>(gt.max_rows)) * kvc * 2u;
    CHECK(cudaMalloc(&gt.ringk, 20u * ring_app) == cudaSuccess);
    CHECK(cudaMalloc(&gt.ringv, 20u * ring_app) == cudaSuccess);
    CHECK(cudaMemset(gt.ringk, 0x5A, 20u * ring_app) == cudaSuccess);
    CHECK(cudaMemset(gt.ringv, 0x5A, 20u * ring_app) == cudaSuccess);
    int ns = 0;
    for (int l = 0; l < 24; ++l) {
      if (mk_mkkv_is_global_layer(static_cast<uint16_t>(l))) {
        CHECK(cudaMalloc(&gt.kc[l], static_cast<size_t>(n_phys) * pg_bytes) == cudaSuccess);
        CHECK(cudaMalloc(&gt.vc[l], static_cast<size_t>(n_phys) * pg_bytes) == cudaSuccess);
        CHECK(cudaMemset(gt.kc[l], 0x5A, static_cast<size_t>(n_phys) * pg_bytes) == cudaSuccess);
        CHECK(cudaMemset(gt.vc[l], 0x5A, static_cast<size_t>(n_phys) * pg_bytes) == cudaSuccess);
      } else {
        gt.sidx[l] = ns++;
      }
    }

    CudaMongrelKvPageSpec sp;
    sp.path = "mp40.mkkv";
    sp.tenant_id = "t-mp";
    sp.has_expected_crc32 = true;
    sp.expected_crc32 = exp_crc;
    sp.expected_sha256 = sha_hex;

    const std::vector<int> phys_pages = {2, 0, 1}; // run 0 = {2} (1 page), run 1 = {0, 1} (2 coalesced pages!)
    int end_pos = 0, swa_min_pos = -1;
    std::vector<int> toks;
    std::string err;
    CHECK(inferd::cuda_mk::hydrate_gl_gpu(mpol, gt, 0, phys_pages, {sp}, "", salt_buf, end_pos, toks, swa_min_pos, err));
    CHECK(end_pos == static_cast<int>(n_tok));
    CHECK(swa_min_pos == 0); // full SWA populated!

    // Verify bit-exact GPU contents on BF16 global layer 5, INT8 global layer 23, and INT4 SWA layer 0!
    auto check_global_layer = [&](int lid) {
      std::vector<float> rk(ne), rv(ne);
      CHECK(mk_mkkv_dequantize_layer(&ref, static_cast<uint32_t>(lid), rk.data(), rv.data(), ne) == MK_OK);
      std::vector<uint16_t> ek(ne), ev(ne);
      for (size_t i = 0; i < ne; ++i) {
        CHECK(mk_f32_to_bf16_finite(rk[i], &ek[i]) == MK_OK);
        CHECK(mk_f32_to_bf16_finite(rv[i], &ev[i]) == MK_OK);
      }
      std::vector<uint16_t> hk(static_cast<size_t>(n_phys) * static_cast<size_t>(gt.kpage) * kvc),
          hv(static_cast<size_t>(n_phys) * static_cast<size_t>(gt.kpage) * kvc);
      CHECK(cudaMemcpy(hk.data(), gt.kc[lid], static_cast<size_t>(n_phys) * pg_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
      CHECK(cudaMemcpy(hv.data(), gt.vc[lid], static_cast<size_t>(n_phys) * pg_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
      for (size_t lp = 0; lp < phys_pages.size(); ++lp) {
        const size_t pp = static_cast<size_t>(phys_pages[lp]);
        const size_t t0 = lp * gt.kpage;
        const size_t take = std::min(static_cast<size_t>(gt.kpage), static_cast<size_t>(n_tok) - t0);
        CHECK(std::memcmp(hk.data() + pp * gt.kpage * kvc, ek.data() + t0 * kvc, take * kvc * 2u) == 0);
        CHECK(std::memcmp(hv.data() + pp * gt.kpage * kvc, ev.data() + t0 * kvc, take * kvc * 2u) == 0);
        for (size_t j = take * kvc; j < static_cast<size_t>(gt.kpage) * kvc; ++j) {
          CHECK(hk[pp * gt.kpage * kvc + j] == 0u);
          CHECK(hv[pp * gt.kpage * kvc + j] == 0u);
        }
      }
      // Unused physical page 3 must remain untouched (0x5A5A)!
      for (size_t j = 0; j < static_cast<size_t>(gt.kpage) * kvc; ++j) {
        CHECK(hk[3u * gt.kpage * kvc + j] == 0x5A5Au);
      }
    };
    check_global_layer(5);
    check_global_layer(23);

    // Verify SWA layer 0 ring wraparound (tokens 8..39 placed at ring_idx = t % 32)
    {
      std::vector<float> rk(ne), rv(ne);
      CHECK(mk_mkkv_dequantize_layer(&ref, 0u, rk.data(), rv.data(), ne) == MK_OK);
      std::vector<uint16_t> ek(ne);
      for (size_t i = 0; i < ne; ++i) CHECK(mk_f32_to_bf16_finite(rk[i], &ek[i]) == MK_OK);
      std::vector<uint16_t> hr(static_cast<size_t>(gt.ring_cap) * kvc);
      CHECK(cudaMemcpy(hr.data(), gt.ringk, hr.size() * 2u, cudaMemcpyDeviceToHost) == cudaSuccess);
      for (size_t t = n_tok - gt.ring_cap; t < n_tok; ++t) {
        const size_t ri = t % static_cast<size_t>(gt.ring_cap);
        CHECK(std::memcmp(hr.data() + ri * kvc, ek.data() + t * kvc, kvc * 2u) == 0);
      }
    }

    for (int l = 0; l < 24; ++l) {
      if (gt.sidx[l] < 0) { cudaFree(gt.kc[l]); cudaFree(gt.vc[l]); }
    }
    cudaFree(gt.ringk);
    cudaFree(gt.ringv);
    mk_mkkv_page_free(&ref);
    mk_free(enc);
    std::filesystem::remove_all(tmp_dir);
  }

  // ---- 4. Wave 2: scope_id=8 ('generic_global') 30L coverage + Pinned Staging Slab + GPU Hydrated Cache ----
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / ("inferd_cuda_mk_w2_" + std::to_string(::getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    inferd::cuda_mk::clear_gpu_hydrated_cache();
    inferd::cuda_mk::reset_gpu_hydrated_cache_stats();
    CHECK(inferd::cuda_mk::kDefaultGpuHydratedCacheBytes == 2ull * 1024ull * 1024ull * 1024ull);
    CHECK(inferd::cuda_mk::kDefaultGpuHydratedCacheEntries == 16u);
    inferd::cuda_mk::set_gpu_hydrated_cache_limits(64u * 1024u * 1024u, 4u);

    // Build Gemma 4 30L-style scope_id=8 (generic_global: [5, 11, 17, 23, 29]) MKKV v2 page.
    const uint32_t n_tok = 20u;
    const uint16_t hkv = 2u, dh = 128u;
    const size_t kvc = size_t{hkv} * dh;
    const size_t ne = size_t{n_tok} * kvc;
    const std::vector<uint16_t> glob30 = {5u, 11u, 17u, 23u, 29u};
    std::vector<std::vector<float>> gk(glob30.size()), gv(glob30.size());
    std::vector<mk_mkkv_layer_input_t> ginp(glob30.size());
    for (size_t i = 0; i < glob30.size(); ++i) {
      gk[i].resize(ne);
      gv[i].resize(ne);
      for (size_t j = 0; j < ne; ++j) {
        gk[i][j] = static_cast<float>(static_cast<int>((j + i * 17u) % 29) - 14) * 0.125f;
        gv[i][j] = static_cast<float>(static_cast<int>((j + i * 13u) % 23) - 11) * 0.125f;
      }
      mk_mkkv_quant_t q = (i == glob30.size() - 1u) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_BF16;
      ginp[i] = mk_mkkv_layer_input_t{glob30[i], dh, 1u, q, gk[i].data(), gv[i].data()};
    }
    uint8_t *enc8 = nullptr;
    size_t enc8_len = 0u;
    CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tok, hkv, ginp.data(), glob30.size(), 0, &enc8, &enc8_len) == MK_OK);
    {
      std::ofstream ofs(tmp_dir / "g4_30l_s8.mkkv", std::ios::binary);
      ofs.write(reinterpret_cast<const char *>(enc8), static_cast<std::streamsize>(enc8_len));
    }

    // Also build a 24L fa_5_11_17_23 page (missing global layer 29!) to verify fail-closed rejection on 30L target.
    uint8_t *enc24 = nullptr;
    size_t enc24_len = 0u;
    CHECK(mk_mkkv_encode_v2(MK_SCOPE_FA_5_11_17_23, n_tok, hkv, ginp.data(), 4u, 0, &enc24, &enc24_len) == MK_OK);
    {
      std::ofstream ofs(tmp_dir / "g4_24l_partial.mkkv", std::ios::binary);
      ofs.write(reinterpret_cast<const char *>(enc24), static_cast<std::streamsize>(enc24_len));
    }

    auto make_spec_and_salt = [&](const std::string &name, const uint8_t *bytes, size_t len, const std::string &tenant) {
      uint8_t dig[MK_SHA256_BYTES];
      mk_sha256(bytes, len, dig);
      char hex[MK_SHA256_HEX_LEN + 1u];
      mk_hex_encode(dig, MK_SHA256_BYTES, hex);
      const char *shas[1] = {hex};
      char sbuf[MK_CACHE_SALT_BUF_LEN];
      CHECK(mk_derive_cache_salt(tenant.c_str(), 0u, nullptr, nullptr, shas, 1u, sbuf) == MK_OK);
      CudaMongrelKvPageSpec sp;
      sp.path = name;
      sp.tenant_id = tenant;
      sp.has_expected_crc32 = true;
      sp.expected_crc32 = mk_crc32(bytes, len);
      sp.expected_sha256 = hex;
      return std::make_pair(sp, std::string(sbuf));
    };

    inferd::cuda_mk::Policy pol30;
    pol30.allowed_dirs.push_back(tmp_dir);

    inferd::cuda_mk::GlGpuTarget gt30;
    gt30.n_layers = 30;
    gt30.hkv = hkv;
    gt30.dh = dh;
    gt30.kpage = 16;
    gt30.max_ctx = 4096;
    gt30.max_slots = 2;
    gt30.ring_cap = 32;
    gt30.max_rows = 16;
    gt30.st = st;
    gt30.kc.assign(30, nullptr);
    gt30.vc.assign(30, nullptr);
    gt30.sidx.assign(30, -1);

    const int n_phys = 4;
    const size_t pg_bytes = static_cast<size_t>(gt30.kpage) * kvc * 2u;
    const size_t ring_app =
        (static_cast<size_t>(gt30.max_slots) * static_cast<size_t>(gt30.ring_cap) + static_cast<size_t>(gt30.max_rows)) * kvc * 2u;
    CHECK(cudaMalloc(&gt30.ringk, 25u * ring_app) == cudaSuccess);
    CHECK(cudaMalloc(&gt30.ringv, 25u * ring_app) == cudaSuccess);
    int ns = 0;
    for (int l = 0; l < 30; ++l) {
      const bool is_g = (l == 5 || l == 11 || l == 17 || l == 23 || l == 29);
      if (is_g) {
        CHECK(cudaMalloc(&gt30.kc[l], static_cast<size_t>(n_phys) * pg_bytes) == cudaSuccess);
        CHECK(cudaMalloc(&gt30.vc[l], static_cast<size_t>(n_phys) * pg_bytes) == cudaSuccess);
      } else {
        gt30.sidx[l] = ns++;
      }
    }

    auto [sp_s8, salt_s8] = make_spec_and_salt("g4_30l_s8.mkkv", enc8, enc8_len, "tenant-a");
    int end_pos = 0, swa_min = -1;
    std::vector<int> toks;
    std::string err;

    // 4a. Cold hydrate (cache miss -> 1 pinned H2D slab + GPU cache store).
    CHECK(inferd::cuda_mk::hydrate_gl_gpu(pol30, gt30, 0, {0, 1}, {sp_s8}, "", salt_s8, end_pos, toks, swa_min, err));
    CHECK(end_pos == static_cast<int>(n_tok));
    CHECK(swa_min == static_cast<int>(n_tok));
    auto st1 = inferd::cuda_mk::gpu_hydrated_cache_stats();
    CHECK(st1.misses == 1u && st1.hits == 0u && st1.pinned_h2d_slabs == 1u && st1.entries == 1u);

    // 4b. Warm hydrate on DIFFERENT slot & DIFFERENT physical pages {3, 2}: pure GPU D2D hit!
    CHECK(inferd::cuda_mk::hydrate_gl_gpu(pol30, gt30, 1, {3, 2}, {sp_s8}, "", salt_s8, end_pos, toks, swa_min, err));
    CHECK(end_pos == static_cast<int>(n_tok));
    CHECK(swa_min == static_cast<int>(n_tok));
    auto st2 = inferd::cuda_mk::gpu_hydrated_cache_stats();
    CHECK(st2.misses == 1u && st2.hits == 1u && st2.pinned_h2d_slabs == 1u && st2.d2d_hydrations == 1u);

    // Verify bit-exact parity between cold pages {0,1} and warm D2D pages {3,2} on global layer 29!
    std::vector<uint16_t> h_k(static_cast<size_t>(n_phys) * static_cast<size_t>(gt30.kpage) * kvc);
    CHECK(cudaMemcpy(h_k.data(), gt30.kc[29], static_cast<size_t>(n_phys) * pg_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(h_k.data() + 0u * gt30.kpage * kvc, h_k.data() + 3u * gt30.kpage * kvc, pg_bytes) == 0);
    CHECK(std::memcmp(h_k.data() + 1u * gt30.kpage * kvc, h_k.data() + 2u * gt30.kpage * kvc, pg_bytes) == 0);

    // 4c. Cross-tenant isolation: tenant-b MUST miss tenant-a's GPU cache entry!
    auto [sp_s8_b, salt_s8_b] = make_spec_and_salt("g4_30l_s8.mkkv", enc8, enc8_len, "tenant-b");
    CHECK(inferd::cuda_mk::hydrate_gl_gpu(pol30, gt30, 0, {0, 1}, {sp_s8_b}, "", salt_s8_b, end_pos, toks, swa_min, err));
    auto st3 = inferd::cuda_mk::gpu_hydrated_cache_stats();
    CHECK(st3.misses == 2u && st3.hits == 1u && st3.entries == 2u);

    // 4d. Partial-global 24L page missing layer 29 MUST fail closed on 30L target!
    auto [sp_24, salt_24] = make_spec_and_salt("g4_24l_partial.mkkv", enc24, enc24_len, "tenant-a");
    CHECK(!inferd::cuda_mk::hydrate_gl_gpu(pol30, gt30, 0, {0, 1}, {sp_24}, "", salt_24, end_pos, toks, swa_min, err));

    // 4e. strict_bolt_geometry=true MUST reject scope_id=8!
    inferd::cuda_mk::Policy pol_strict = pol30;
    pol_strict.strict_bolt_geometry = true;
    CHECK(!inferd::cuda_mk::hydrate_gl_gpu(pol_strict, gt30, 0, {0, 1}, {sp_s8}, "", salt_s8, end_pos, toks, swa_min, err));

    // 4f. Bounded LRU eviction works cleanly.
    inferd::cuda_mk::set_gpu_hydrated_cache_limits(64u * 1024u * 1024u, 1u);
    auto st4 = inferd::cuda_mk::gpu_hydrated_cache_stats();
    CHECK(st4.entries == 1u && st4.evictions >= 1u);
    inferd::cuda_mk::clear_gpu_hydrated_cache();
    inferd::cuda_mk::clear_pinned_staging_slab();

    for (int l = 0; l < 30; ++l) {
      if (gt30.sidx[l] < 0) { cudaFree(gt30.kc[l]); cudaFree(gt30.vc[l]); }
    }
    cudaFree(gt30.ringk);
    cudaFree(gt30.ringv);
    mk_free(enc8);
    mk_free(enc24);
    std::filesystem::remove_all(tmp_dir);
  }

  // ---- 5. Fix #2: TOCTOU-Safe Stat-Verified Hydrated-First Fast Path under default immutable_page_cache=false ----
  {
    const auto tmp_dir = std::filesystem::temp_directory_path() / ("inferd_cuda_mk_fix2_" + std::to_string(::getpid()));
    std::filesystem::remove_all(tmp_dir);
    std::filesystem::create_directories(tmp_dir);

    inferd::cuda_mk::clear_gpu_hydrated_cache();
    inferd::cuda_mk::reset_gpu_hydrated_cache_stats();
    inferd::cuda_mk::set_gpu_hydrated_cache_limits(64u * 1024u * 1024u, 8u);
    CHECK(inferd::cuda_mk::kDefaultPathMetaCacheEntries == 1024u);

    const uint32_t n_tok = 16u;
    const uint16_t hkv = 2u, dh = 128u;
    const size_t kvc = size_t{hkv} * dh;
    const size_t ne = size_t{n_tok} * kvc;
    const std::vector<uint16_t> glob_lids = {5u, 11u, 17u, 23u};
    std::vector<std::vector<float>> gk(glob_lids.size()), gv(glob_lids.size());
    std::vector<mk_mkkv_layer_input_t> ginp(glob_lids.size());
    for (size_t i = 0; i < glob_lids.size(); ++i) {
      gk[i].resize(ne);
      gv[i].resize(ne);
      for (size_t j = 0; j < ne; ++j) {
        gk[i][j] = static_cast<float>(static_cast<int>((j + i * 19u) % 27) - 13) * 0.125f;
        gv[i][j] = static_cast<float>(static_cast<int>((j + i * 11u) % 21) - 10) * 0.125f;
      }
      ginp[i] = mk_mkkv_layer_input_t{glob_lids[i], dh, 1u, MK_MKKV_QUANT_BF16, gk[i].data(), gv[i].data()};
    }
    uint8_t *enc = nullptr;
    size_t enc_len = 0u;
    CHECK(mk_mkkv_encode_v2(MK_SCOPE_FA_5_11_17_23, n_tok, hkv, ginp.data(), glob_lids.size(), 0, &enc, &enc_len) == MK_OK);
    const auto page_file = tmp_dir / "warm.mkkv";
    {
      std::ofstream ofs(page_file, std::ios::binary);
      ofs.write(reinterpret_cast<const char *>(enc), static_cast<std::streamsize>(enc_len));
    }

    uint8_t dig[MK_SHA256_BYTES];
    mk_sha256(enc, enc_len, dig);
    char good_sha[MK_SHA256_HEX_LEN + 1u];
    mk_hex_encode(dig, MK_SHA256_BYTES, good_sha);
    const uint32_t good_crc = mk_crc32(enc, enc_len);

    auto derive_salt = [&](const std::string &tenant) {
      const char *shas[1] = {good_sha};
      char sbuf[MK_CACHE_SALT_BUF_LEN];
      CHECK(mk_derive_cache_salt(tenant.c_str(), 0u, nullptr, nullptr, shas, 1u, sbuf) == MK_OK);
      return std::string(sbuf);
    };

    inferd::cuda_mk::Policy pol;
    pol.allowed_dirs.push_back(tmp_dir);
    CHECK(!pol.immutable_page_cache);
    CHECK(!pol.strict_disk_reverify);

    inferd::cuda_mk::GlGpuTarget gt;
    gt.n_layers = 24;
    gt.hkv = hkv;
    gt.dh = dh;
    gt.kpage = 16;
    gt.max_ctx = 4096;
    gt.max_slots = 2;
    gt.ring_cap = 32;
    gt.max_rows = 16;
    gt.st = st;
    gt.kc.assign(24, nullptr);
    gt.vc.assign(24, nullptr);
    gt.sidx.assign(24, -1);

    const int n_phys = 4;
    const size_t pg_bytes = static_cast<size_t>(gt.kpage) * kvc * 2u;
    const size_t ring_app =
        (static_cast<size_t>(gt.max_slots) * static_cast<size_t>(gt.ring_cap) + static_cast<size_t>(gt.max_rows)) * kvc * 2u;
    CHECK(cudaMalloc(&gt.ringk, 20u * ring_app) == cudaSuccess);
    CHECK(cudaMalloc(&gt.ringv, 20u * ring_app) == cudaSuccess);
    int ns = 0;
    for (int l = 0; l < 24; ++l) {
      if (mk_mkkv_is_global_layer(static_cast<uint16_t>(l))) {
        CHECK(cudaMalloc(&gt.kc[l], static_cast<size_t>(n_phys) * pg_bytes) == cudaSuccess);
        CHECK(cudaMalloc(&gt.vc[l], static_cast<size_t>(n_phys) * pg_bytes) == cudaSuccess);
      } else {
        gt.sidx[l] = ns++;
      }
    }

    CudaMongrelKvPageSpec sp;
    sp.path = "warm.mkkv";
    sp.tenant_id = "tenant-a";
    sp.has_expected_crc32 = true;
    sp.expected_crc32 = good_crc;
    sp.expected_sha256 = good_sha;
    const std::string salt_a = derive_salt("tenant-a");

    int end_pos = 0, swa_min = -1;
    std::vector<int> toks;
    std::string err;

    // 5a. Cold hydrate -> 1 disk read, populates GPU cache + lightweight path_meta.
    CHECK(inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 0, {0}, {sp}, "", salt_a, end_pos, toks, swa_min, err));
    auto st1 = inferd::cuda_mk::gpu_hydrated_cache_stats();
    CHECK(st1.disk_reads == 1u);
    CHECK(st1.path_meta_entries == 1u);
    CHECK(st1.stat_path_hits == 0u);
    CHECK(st1.hits == 0u && st1.misses == 1u);

    // 5b. Warm hydrate under default `immutable_page_cache=false` -> ZERO disk read, ZERO re-hash, exact GPU state!
    CHECK(inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 1, {2}, {sp}, "", salt_a, end_pos, toks, swa_min, err));
    auto st2 = inferd::cuda_mk::gpu_hydrated_cache_stats();
    CHECK(st2.disk_reads == 1u);
    CHECK(st2.stat_path_hits == 1u);
    CHECK(st2.hits == 1u && st2.d2d_hydrations == 1u);
    std::vector<uint16_t> h_k(static_cast<size_t>(n_phys) * static_cast<size_t>(gt.kpage) * kvc);
    CHECK(cudaMemcpy(h_k.data(), gt.kc[23], static_cast<size_t>(n_phys) * pg_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
    CHECK(std::memcmp(h_k.data() + 0u * gt.kpage * kvc, h_k.data() + 2u * gt.kpage * kvc, pg_bytes) == 0);

    // 5c. Fail-closed digest-pin mismatch on warm stat-verified hit (ZERO disk read!).
    {
      CudaMongrelKvPageSpec bad_sha = sp;
      bad_sha.expected_sha256[0] = (bad_sha.expected_sha256[0] == '0') ? '1' : '0';
      CHECK(!inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 1, {2}, {bad_sha}, "", salt_a, end_pos, toks, swa_min, err));

      CudaMongrelKvPageSpec bad_crc = sp;
      bad_crc.expected_crc32 ^= 1u;
      CHECK(!inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 1, {2}, {bad_crc}, "", salt_a, end_pos, toks, swa_min, err));

      CHECK(inferd::cuda_mk::gpu_hydrated_cache_stats().disk_reads == 1u);
    }

    // 5d. `strict_disk_reverify=true` forces full disk re-read on every hit.
    {
      inferd::cuda_mk::Policy pol_strict = pol;
      pol_strict.strict_disk_reverify = true;
      CHECK(inferd::cuda_mk::hydrate_gl_gpu(pol_strict, gt, 1, {3}, {sp}, "", salt_a, end_pos, toks, swa_min, err));
      CHECK(inferd::cuda_mk::hydrate_gl_gpu(pol_strict, gt, 1, {3}, {sp}, "", salt_a, end_pos, toks, swa_min, err));
      auto sts = inferd::cuda_mk::gpu_hydrated_cache_stats();
      CHECK(sts.disk_reads == 3u);
      CHECK(sts.stat_path_hits == 1u);
    }

    // 5e. Symlink rejection (`O_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW`) on leaf AND directory component.
    {
      const auto sym_page = tmp_dir / "warm_sym.mkkv";
      CHECK(::symlink(page_file.c_str(), sym_page.c_str()) == 0);
      CudaMongrelKvPageSpec sp_sym = sp;
      sp_sym.path = "warm_sym.mkkv";
      CHECK(!inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 0, {0}, {sp_sym}, "", salt_a, end_pos, toks, swa_min, err));

      const auto real_sub = tmp_dir / "real_sub";
      std::filesystem::create_directories(real_sub);
      {
        std::ofstream ofs(real_sub / "inner.mkkv", std::ios::binary);
        ofs.write(reinterpret_cast<const char *>(enc), static_cast<std::streamsize>(enc_len));
      }
      const auto sym_sub = tmp_dir / "sym_sub";
      CHECK(::symlink(real_sub.c_str(), sym_sub.c_str()) == 0);
      CudaMongrelKvPageSpec sp_sub = sp;
      sp_sub.path = "sym_sub/inner.mkkv";
      CHECK(!inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 0, {0}, {sp_sub}, "", salt_a, end_pos, toks, swa_min, err));
    }

    // 5f. Per-tenant invalidation evicts only target tenant while keeping sibling tenant warm.
    {
      CudaMongrelKvPageSpec sp_b = sp;
      sp_b.tenant_id = "tenant-b";
      const std::string salt_b = derive_salt("tenant-b");
      CHECK(inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 0, {0}, {sp_b}, "", salt_b, end_pos, toks, swa_min, err));
      const uint64_t reads_after_b = inferd::cuda_mk::gpu_hydrated_cache_stats().disk_reads;
      inferd::cuda_mk::invalidate_path_meta_for_tenant("tenant-b");
      CHECK(inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 1, {2}, {sp}, "", salt_a, end_pos, toks, swa_min, err));
      CHECK(inferd::cuda_mk::gpu_hydrated_cache_stats().disk_reads == reads_after_b);
    }

    // 5g. Same-size in-place O_WRONLY overwrite + mtime restore (`utimensat`) changing `ctime`
    //     MUST evict stale metadata and detect corrupted bytes fail-closed!
    {
      struct stat st_before{};
      CHECK(::stat(page_file.c_str(), &st_before) == 0);
      struct timespec ts_sleep{0, 20000000L}; // 20 ms
      ::nanosleep(&ts_sleep, nullptr);

      std::vector<uint8_t> tampered(enc, enc + enc_len);
      tampered.back() ^= 0x01u;
      const int wfd = ::open(page_file.c_str(), O_WRONLY | O_NOFOLLOW);
      CHECK(wfd >= 0);
      size_t off = 0u;
      while (off < tampered.size()) {
        const ssize_t n = ::write(wfd, tampered.data() + off, tampered.size() - off);
        CHECK(n > 0);
        off += static_cast<size_t>(n);
      }
      CHECK(::fsync(wfd) == 0);
      ::close(wfd);

      struct timespec restore[2] = {st_before.st_atim, st_before.st_mtim};
      CHECK(::utimensat(AT_FDCWD, page_file.c_str(), restore, 0) == 0);

      struct stat st_after{};
      CHECK(::stat(page_file.c_str(), &st_after) == 0);
      CHECK(st_before.st_dev == st_after.st_dev);
      CHECK(st_before.st_ino == st_after.st_ino);
      CHECK(st_before.st_size == st_after.st_size);
      CHECK(st_before.st_mtim.tv_sec == st_after.st_mtim.tv_sec);
      CHECK(st_before.st_mtim.tv_nsec == st_after.st_mtim.tv_nsec);
      CHECK(st_before.st_ctim.tv_sec != st_after.st_ctim.tv_sec ||
            st_before.st_ctim.tv_nsec != st_after.st_ctim.tv_nsec);

      const auto pre_t = inferd::cuda_mk::gpu_hydrated_cache_stats();
      CHECK(!inferd::cuda_mk::hydrate_gl_gpu(pol, gt, 1, {2}, {sp}, "", salt_a, end_pos, toks, swa_min, err));
      const auto post_t = inferd::cuda_mk::gpu_hydrated_cache_stats();
      CHECK(post_t.stat_path_stale_evictions > pre_t.stat_path_stale_evictions);
      CHECK(post_t.disk_reads > pre_t.disk_reads);
    }

    inferd::cuda_mk::clear_gpu_hydrated_cache();
    inferd::cuda_mk::clear_pinned_staging_slab();
    for (int l = 0; l < 24; ++l) {
      if (gt.sidx[l] < 0) { cudaFree(gt.kc[l]); cudaFree(gt.vc[l]); }
    }
    cudaFree(gt.ringk);
    cudaFree(gt.ringv);
    mk_free(enc);
    std::filesystem::remove_all(tmp_dir);
  }

  cudaStreamDestroy(st);
  std::cout << "inferd mongrelkv CUDA GPU (FN MHSP + GL MKKV) live hydration tests: ALL PASS\n";
  return 0;
}

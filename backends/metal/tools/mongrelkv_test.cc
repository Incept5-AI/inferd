// Host-only C++20 conformance, security, 8-bit KV8 paged packing, and live sched_engine+Scheduler+CacheView+SpillTier
// hydration & isolation tests for inferd's opt-in MongrelKV integration.
// Build (Linux/macOS; src/inferd_mongrelkv.h itself compiles cleanly under strict -Wall -Wextra -Werror):
//   g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -Wno-missing-field-initializers -fsanitize=address,undefined -fno-sanitize-recover=all -Isrc -isystem ../../../mongrelkv/c tools/mongrelkv_test.cc -o build/mongrelkv_test -lm -lpthread
//   clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -Wno-missing-field-initializers -fsanitize=address,undefined -fno-sanitize-recover=all -Isrc -isystem ../../../mongrelkv/c tools/mongrelkv_test.cc -o build/mongrelkv_test -lm -lpthread
#include <unistd.h>

#define MONGRELKV_STATIC
#define MONGRELKV_IMPLEMENTATION
#include <mongrelkv.h>
#include "inferd_mongrelkv.h"
#include "core/json.h"
#include "core/scheduler.h"
#include "sched_engine.h"
#include "stub_model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <vector>

namespace {

using namespace inferd::mongrelkv;

struct Fail final : std::runtime_error {
  using std::runtime_error::runtime_error;
};

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::ostringstream _oss;                                                                     \
      _oss << __FILE__ << ":" << __LINE__ << ": CHECK failed: " << #cond;                          \
      throw Fail(_oss.str());                                                                      \
    }                                                                                              \
  } while (false)

#define CHECK_THROWS_KIND(expr, expectedKind)                                                      \
  do {                                                                                             \
    bool _caught = false;                                                                          \
    try {                                                                                          \
      (void)(expr);                                                                                \
    } catch (const Error &_e) {                                                                    \
      _caught = true;                                                                              \
      if (_e.kind() != (expectedKind)) {                                                           \
        std::ostringstream _oss;                                                                   \
        _oss << __FILE__ << ":" << __LINE__ << ": expected ErrorKind "                             \
             << static_cast<int>(expectedKind) << " got " << static_cast<int>(_e.kind())           \
             << " (" << _e.what() << ")";                                                          \
        throw Fail(_oss.str());                                                                    \
      }                                                                                            \
    }                                                                                              \
    if (!_caught) {                                                                                \
      std::ostringstream _oss;                                                                     \
      _oss << __FILE__ << ":" << __LINE__ << ": expected throw for: " << #expr;                    \
      throw Fail(_oss.str());                                                                      \
    }                                                                                              \
  } while (false)

std::filesystem::path conformance_dir(int argc, char **argv) {
  if (argc > 1 && argv[1] && *argv[1]) return std::filesystem::path(argv[1]);
  if (const char *k = knob::raw(KN::MONGRELKV_CONFORMANCE_DIR); k && *k) {
    return std::filesystem::path(k);
  }
  return std::filesystem::path("../../../mongrelkv/conformance");
}

std::vector<uint8_t> read_all(const std::filesystem::path &p) {
  std::ifstream in(p, std::ios::binary);
  CHECK(in.good());
  in.seekg(0, std::ios::end);
  const std::streamoff sz = in.tellg();
  CHECK(sz >= 0);
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> out(static_cast<size_t>(sz));
  if (sz > 0) in.read(reinterpret_cast<char *>(out.data()), sz);
  return out;
}

void write_all(const std::filesystem::path &p, const std::vector<uint8_t> &bytes) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  CHECK(out.good());
  if (!bytes.empty()) out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  CHECK(out.good());
}

void write_text(const std::filesystem::path &p, std::string_view text) {
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  CHECK(out.good());
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  CHECK(out.good());
}

std::string sha256_f32_le(const float *data, size_t n) {
  mk_sha256_ctx_t ctx;
  mk_sha256_init(&ctx);
  if (n > 0u) mk_sha256_update(&ctx, reinterpret_cast<const uint8_t *>(data), n * sizeof(float));
  uint8_t dig[MK_SHA256_BYTES];
  mk_sha256_final(&ctx, dig);
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(dig, MK_SHA256_BYTES, hex);
  return std::string(hex, MK_SHA256_HEX_LEN);
}

std::string hex32(const uint8_t raw[MK_SHA256_BYTES]) {
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(raw, MK_SHA256_BYTES, hex);
  return std::string(hex, MK_SHA256_HEX_LEN);
}

struct TempDir final {
  std::filesystem::path path;
  TempDir() {
    std::string tmpl = (std::filesystem::temp_directory_path() / "inferd_mk_test_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    char *d = ::mkdtemp(buf.data());
    CHECK(d != nullptr);
    path = d;
  }
  ~TempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

// Host-only StubModel subclass with real byte-backed KV8/state regions for live Scheduler + SpillTier testing!
struct SpillStubModel final : StubModel {
  std::vector<char> blk_mem, slot_mem;
  SpillStubModel(int slots, int blocks)
      : StubModel(slots, blocks, /*max_seqs=*/4, /*vocab=*/1000,
                  [](int, int, std::string &) { return 999; }) {
    L.specs[0].prec = core::Precision::I8;
    L.specs[0].scales = true;
    blk_mem.assign(static_cast<size_t>(blocks) * L.block_bytes(), 0x11);
    slot_mem.assign(static_cast<size_t>(slots) * L.slot_bytes(), 0x22);
  }
  void block_regions(int b, const core::RegionFn &f) override {
    f(blk_mem.data() + static_cast<size_t>(b) * L.block_bytes(), L.block_bytes());
  }
  void slot_regions(int s, const core::RegionFn &f) override {
    f(slot_mem.data() + static_cast<size_t>(s) * L.slot_bytes(), L.slot_bytes());
  }
};

void test_positive_conformance_all_11(const std::filesystem::path &conf, const json::Value &vectors) {
  Policy pol;
  pol.allowed_dirs.push_back(conf);
  pol.strict_bolt_geometry = true;

  size_t mkkv_n = 0u, mhsp_n = 0u, chsp_n = 0u;
  for (const auto &v : vectors["positive"].a) {
    const std::string &fmt = v["format"].s;
    const std::string &rel = v["path"].s;
    const std::string &exp_sha = v["sha256"].s;
    const uint32_t exp_crc = static_cast<uint32_t>(v["crc32"].ll);

    const auto raw = read_all(conf / rel);
    CHECK(sha256_hex(raw.data(), raw.size()) == exp_sha);
    CHECK(mk_crc32(raw.data(), raw.size()) == exp_crc);

    if (fmt == "MKKV") {
      ++mkkv_n;
      mk_mkkv_page_t pg{};
      CHECK(mk_mkkv_parse(raw.data(), raw.size(), 1, &pg) == MK_OK);
      mk_sha256_ctx_t ctx;
      mk_sha256_init(&ctx);
      for (uint16_t li = 0; li < pg.n_layers; ++li) {
        const size_t n = size_t{pg.n_tokens} * pg.n_kv_heads * pg.layers[li].head_dim;
        std::vector<float> k(n), val(n);
        CHECK(mk_mkkv_dequantize_layer(&pg, li, k.data(), val.data(), n) == MK_OK);
        mk_sha256_update(&ctx, reinterpret_cast<const uint8_t *>(k.data()), n * sizeof(float));
        mk_sha256_update(&ctx, reinterpret_cast<const uint8_t *>(val.data()), n * sizeof(float));
      }
      uint8_t dig[MK_SHA256_BYTES];
      mk_sha256_final(&ctx, dig);
      CHECK(hex32(dig) == v["dequant_f32_le_sha256"].s);
      const size_t expected_unpop = (pg.n_layers == 5u) ? 19u : 20u;
      mk_mkkv_page_free(&pg);

      PageSpec sp;
      sp.path = rel;
      sp.expected_crc32 = exp_crc;
      sp.expected_sha256 = exp_sha;
      auto hyd = load_and_hydrate(pol, TargetSpec::bolt_e4b(core::Precision::I8), {sp});
      const auto &mk = std::get<SparseMkkvHydration>(hyd);
      CHECK(mk.unpopulated_swa_layers.size() == expected_unpop);
      CHECK(mk.isolation.isolation_key.rfind("mongrelkv:", 0) == 0);
    } else if (fmt == "MHSP") {
      ++mhsp_n;
      mk_mhsp_page_t pg{};
      CHECK(mk_mhsp_decode(raw.data(), raw.size(), &pg) == MK_OK);
      const TargetSpec target = TargetSpec::from_mhsp_page(pg, core::Precision::I8, false);
      mk_sha256_ctx_t kctx, sctx;
      mk_sha256_init(&kctx);
      mk_sha256_init(&sctx);
      for (size_t i = 0; i < pg.n_layer_rows; ++i) {
        const auto &l = pg.layers[i];
        if (l.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
          const size_t n = size_t{pg.envelope.n_pos} * pg.header.n_kv_heads * pg.header.head_dim;
          std::vector<float> k(n), val(n);
          CHECK(mk_hybrid_kv_dequantize(l.k_bytes, l.kv_bytes_len, pg.header.kv_type, pg.envelope.n_pos,
                                        pg.header.n_kv_heads, pg.header.head_dim, k.data(), n) == MK_OK);
          CHECK(mk_hybrid_kv_dequantize(l.v_bytes, l.kv_bytes_len, pg.header.kv_type, pg.envelope.n_pos,
                                        pg.header.n_kv_heads, pg.header.head_dim, val.data(), n) == MK_OK);
          mk_sha256_update(&kctx, reinterpret_cast<const uint8_t *>(k.data()), n * sizeof(float));
          mk_sha256_update(&kctx, reinterpret_cast<const uint8_t *>(val.data()), n * sizeof(float));
        } else if (l.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
          mk_sha256_update(&sctx, reinterpret_cast<const uint8_t *>(l.gdn_state), l.gdn_state_len * sizeof(float));
        }
      }
      uint8_t kd[MK_SHA256_BYTES], sd[MK_SHA256_BYTES];
      mk_sha256_final(&kctx, kd);
      mk_sha256_final(&sctx, sd);
      CHECK(hex32(kd) == v["decoded_kv_f32_le_sha256"].s);
      CHECK(hex32(sd) == v["decoded_state_f32_le_sha256"].s);
      CHECK(sha256_f32_le(pg.ple_conv, pg.ple_conv_len) == v["ple_conv_f32_le_sha256"].s);

      PageSpec sp;
      sp.path = rel;
      sp.expected_crc32 = exp_crc;
      sp.expected_sha256 = exp_sha;
      sp.expected_model_fingerprint = hex32(pg.envelope.model_fingerprint);
      sp.expected_tokenizer_fingerprint = hex32(pg.envelope.tokenizer_fingerprint);
      sp.expected_adapter_fingerprint = hex32(pg.envelope.adapter_fingerprint);
      sp.expected_prefix_token_sha256 = hex32(pg.envelope.prefix_token_sha256);
      mk_mhsp_page_free(&pg);

      auto hyd = load_and_hydrate(pol, target, {sp});
      CHECK(std::holds_alternative<Qwen4MhspHydration>(hyd));
    } else if (fmt == "CHSP") {
      ++chsp_n;
      mk_chsp_page_t pg{};
      CHECK(mk_chsp_decode(raw.data(), raw.size(), &pg) == MK_OK);
      CHECK(pg.header.rope_dim == 0u);
      const TargetSpec target = TargetSpec::from_chsp_page(pg);
      mk_sha256_ctx_t kctx, sctx;
      mk_sha256_init(&kctx);
      mk_sha256_init(&sctx);
      for (size_t i = 0; i < pg.n_attn_layers; ++i) {
        const auto &a = pg.attn_layers[i];
        const size_t n = size_t{pg.envelope.n_pos} * pg.header.n_kv_heads * pg.header.head_dim;
        std::vector<float> k(n), val(n);
        CHECK(mk_hybrid_kv_dequantize(a.k_bytes, a.kv_bytes_len, pg.header.kv_type, pg.envelope.n_pos,
                                      pg.header.n_kv_heads, pg.header.head_dim, k.data(), n) == MK_OK);
        CHECK(mk_hybrid_kv_dequantize(a.v_bytes, a.kv_bytes_len, pg.header.kv_type, pg.envelope.n_pos,
                                      pg.header.n_kv_heads, pg.header.head_dim, val.data(), n) == MK_OK);
        mk_sha256_update(&kctx, reinterpret_cast<const uint8_t *>(k.data()), n * sizeof(float));
        mk_sha256_update(&kctx, reinterpret_cast<const uint8_t *>(val.data()), n * sizeof(float));
      }
      for (size_t i = 0; i < pg.n_mamba_layers; ++i) {
        mk_sha256_update(&sctx, reinterpret_cast<const uint8_t *>(pg.mamba_layers[i].ssm_state),
                         pg.mamba_layers[i].ssm_len * sizeof(float));
      }
      uint8_t kd[MK_SHA256_BYTES], sd[MK_SHA256_BYTES];
      mk_sha256_final(&kctx, kd);
      mk_sha256_final(&sctx, sd);
      CHECK(hex32(kd) == v["decoded_kv_f32_le_sha256"].s);
      CHECK(hex32(sd) == v["decoded_ssm_f32_le_sha256"].s);
      CHECK(sha256_f32_le(pg.last_hidden, pg.last_hidden_len) == v["last_hidden_f32_le_sha256"].s);

      PageSpec sp;
      sp.path = rel;
      sp.expected_crc32 = exp_crc;
      sp.expected_sha256 = exp_sha;
      sp.expected_model_fingerprint = hex32(pg.envelope.model_fingerprint);
      sp.expected_tokenizer_fingerprint = hex32(pg.envelope.tokenizer_fingerprint);
      sp.expected_adapter_fingerprint = hex32(pg.envelope.adapter_fingerprint);
      sp.expected_prefix_token_sha256 = hex32(pg.envelope.prefix_token_sha256);
      mk_chsp_page_free(&pg);

      auto hyd = load_and_hydrate(pol, target, {sp});
      CHECK(std::get<CascadeChspHydration>(hyd).rope_dim == 0u);
    }
  }
  CHECK(mkkv_n == 5u && mhsp_n == 3u && chsp_n == 3u);
}

void test_negative_rope_and_security(const std::filesystem::path &conf, const json::Value &vectors) {
  Policy pol;
  pol.allowed_dirs.push_back(conf);
  pol.strict_bolt_geometry = true;
  const auto &negs = vectors["negative"].a;
  CHECK(negs.size() >= 24u);
  for (const auto &v : negs) {
    PageSpec sp;
    sp.path = v["path"].s;
    const bool allow_sec = v.has("expected_error") && v["expected_error"].s == "prefix_sha_mismatch";
    for (const auto &tgt : {TargetSpec::bolt_e4b(), TargetSpec::qwen4_35b()}) {
      bool caught = false;
      try {
        static_cast<void>(load_and_hydrate(pol, tgt, {sp}));
      } catch (const Error &e) {
        caught = true;
        if (allow_sec) CHECK(e.kind() == ErrorKind::Validation || e.kind() == ErrorKind::Security);
        else CHECK(e.kind() == ErrorKind::Validation);
      }
      CHECK(caught);
    }
  }

  // 3 FP64 RoPE vectors dynamically from vectors.json
  for (const auto &v : vectors["rope"].a) {
    const auto inb = read_all(conf / v["input_f32_path"].s);
    const auto exb = read_all(conf / v["expected_f32_path"].s);
    const size_t n_vec = static_cast<size_t>(v["n_vectors"].ll);
    const size_t hd = static_cast<size_t>(v["head_dim"].ll);
    std::vector<float> buf(n_vec * hd), exp(n_vec * hd);
    std::memcpy(buf.data(), inb.data(), inb.size());
    std::memcpy(exp.data(), exb.data(), exb.size());
    mk_rope_style_t style = MK_ROPE_PROPORTIONAL;
    if (v["style"].s == "neox") style = MK_ROPE_NEOX;
    else if (v["style"].s == "norm") style = MK_ROPE_NORM;
    mk_rope_params_t rp{};
    rp.style = style;
    rp.head_dim = hd;
    rp.rope_dim = static_cast<size_t>(v["rope_dim"].ll);
    rp.rope_base = v["rope_base"].n;
    rp.freq_scale = v["freq_scale"].n;
    rp.has_k_norm_after_rope = 0;
    CHECK(mk_rope_rebase_keys_f32(buf.data(), n_vec, v["delta_pos"].ll, &rp) == MK_OK);
    float ma = 0.0f;
    for (size_t i = 0; i < buf.size(); ++i) ma = std::max(ma, std::fabs(buf[i] - exp[i]));
    CHECK(ma <= 1e-6f);
    CHECK(sha256_f32_le(buf.data(), buf.size()) == v["expected_sha256"].s);
  }

  // Bolt E4B partial RoPE geometry: rope_dim=128 preserves all 384 unrotated dims bit-exact at pos_offset=64!
  const TargetSpec bolt = TargetSpec::bolt_e4b();
  CHECK(bolt.global_head_dim == 512u && bolt.global_rope_dim == 128u);
  {
    PageSpec p0, p64;
    p0.path = "positive/mkkv_v2_mixed_l23q8_restq4.mkkv";
    p0.pos_offset = 0u;
    p64.path = p0.path;
    p64.pos_offset = 64u;
    const auto h0 = std::get<SparseMkkvHydration>(load_and_hydrate(pol, bolt, {p0}));
    const auto h64 = std::get<SparseMkkvHydration>(load_and_hydrate(pol, bolt, {p64}));
    for (size_t li = 0; li < h0.layers.size(); ++li) {
      CHECK(h0.layers[li].v_htd == h64.layers[li].v_htd);
      const size_t nvecs = size_t{h0.n_kv_heads} * h0.total_tokens;
      bool changed = false;
      for (size_t vi = 0; vi < nvecs; ++vi) {
        const size_t base = vi * 512u;
        for (size_t d = 64u; d < 256u; ++d) {
          CHECK(std::memcmp(&h0.layers[li].k_htd[base + d], &h64.layers[li].k_htd[base + d], sizeof(float)) == 0);
        }
        for (size_t d = 320u; d < 512u; ++d) {
          CHECK(std::memcmp(&h0.layers[li].k_htd[base + d], &h64.layers[li].k_htd[base + d], sizeof(float)) == 0);
        }
        for (size_t d = 0u; d < 64u; ++d) {
          if (h0.layers[li].k_htd[base + d] != h64.layers[li].k_htd[base + d]) changed = true;
        }
      }
      CHECK(changed);
    }
  }

  // Disabled policy fails closed without disk I/O
  Policy disabled;
  PageSpec any_sp;
  any_sp.path = "missing.mkkv";
  CHECK_THROWS_KIND(load_and_hydrate(disabled, bolt, {any_sp}), ErrorKind::Disabled);

  // Bound security bundle + pretty-printed canonical HMAC + duplicate/unknown/unbound/>4 MiB manifest rejection!
  const auto &bb = vectors["security"]["bound_bundle"];
  Policy bpol;
  bpol.allowed_dirs.push_back(conf);
  const std::string bkey = bb["hmac_key_utf8"].s;
  bpol.hmac_key.assign(bkey.begin(), bkey.end());
  bpol.require_manifest = bpol.require_checksum = bpol.require_system_prompt_sha256 = bpol.require_base_fingerprint = true;
  CHECK(bpol.load_model_dir_base_fingerprint(conf / "security"));
  const std::string sys = bb["expected_system_prompt_sha256"].s;
  PageSpec bsp;
  bsp.path = bb["page_path"].s;
  bsp.expected_crc32 = static_cast<uint32_t>(bb["expected_crc32"].ll);
  bsp.expected_sha256 = bb["expected_page_sha256"].s;
  CHECK(std::get<SparseMkkvHydration>(load_and_hydrate(bpol, bolt, {bsp}, sys)).total_tokens == 4u);

  // Negative security: wrong sys, wrong fp, wrong is_oscar_rv_folded, corrupt crc32, wrong hmac
  CHECK_THROWS_KIND(load_and_hydrate(bpol, bolt, {bsp}, std::string(64, '0')), ErrorKind::Security);
  Policy bad_oscar = bpol;
  bad_oscar.expected_is_oscar_rv_folded = false;
  CHECK_THROWS_KIND(load_and_hydrate(bad_oscar, bolt, {bsp}, sys), ErrorKind::Security);
  Policy bad_hmac = bpol;
  const std::string wkey = "wrong-hmac-key";
  bad_hmac.hmac_key.assign(wkey.begin(), wkey.end());
  CHECK_THROWS_KIND(load_and_hydrate(bad_hmac, bolt, {bsp}, sys), ErrorKind::Security);
  PageSpec bad_crc;
  bad_crc.path = "negative/mkkv_corrupt_crc32.mkkv";
  bad_crc.expected_crc32 = static_cast<uint32_t>(bb["expected_crc32"].ll);
  Policy plain;
  plain.allowed_dirs.push_back(conf);
  CHECK_THROWS_KIND(load_and_hydrate(plain, bolt, {bad_crc}), ErrorKind::Security);

  // Conformance security negative manifests (duplicate key, unknown field, unbound HMAC) + pretty-print + >4 MiB!
  if (std::filesystem::exists(conf / "security/unbound_hmac_manifest.json")) {
    Policy hp;
    hp.allowed_dirs.push_back(conf);
    hp.hmac_key.assign(bkey.begin(), bkey.end());
    PageSpec us;
    us.path = bb["page_path"].s;
    us.manifest_path = "security/unbound_hmac_manifest.json";
    us.raw_path = bb["raw_path"].s;
    CHECK_THROWS_KIND(load_and_hydrate(hp, bolt, {us}), ErrorKind::Security);
  }
  if (std::filesystem::exists(conf / "security/duplicate_key_manifest.json")) {
    PageSpec ds;
    ds.path = bb["page_path"].s;
    ds.manifest_path = "security/duplicate_key_manifest.json";
    CHECK_THROWS_KIND(load_and_hydrate(plain, bolt, {ds}), ErrorKind::Security);
  }
  if (std::filesystem::exists(conf / "security/unknown_field_manifest.json")) {
    PageSpec ks;
    ks.path = bb["page_path"].s;
    ks.manifest_path = "security/unknown_field_manifest.json";
    CHECK_THROWS_KIND(load_and_hydrate(plain, bolt, {ks}), ErrorKind::Security);
  }

  // POSIX confinement + P_orig + pretty-printed HMAC + escaped dup + huge manifest + hybrid provenance!
  TempDir tmp, outside;
  write_all(outside.path / "secret.mkkv", read_all(conf / "positive/mkkv_v1_bf16.mkkv"));
  write_text(outside.path / "secret.manifest.json", R"({"captured_token_origin": 0})");
  auto make_full_manifest = [&](uint32_t origin, const std::string &ref, const std::vector<uint8_t> &raw_b,
                                const std::vector<uint8_t> &page_b) {
    uint8_t rh[MK_SHA256_BYTES], cb[MK_SHA256_BYTES];
    mk_sha256(raw_b.data(), raw_b.size(), rh);
    CHECK(mk_combined_page_checksum(raw_b.data(), raw_b.size(), page_b.data(), page_b.size(), cb) == MK_OK);
    return std::string(R"({"memory_id":1,"revision_id":1,"parent_id":null,"lineage_id":1,"principal_scope":[1,1],)") +
           R"("policy_generation":1,"transaction_generation":1,"valid_from_ts":1700000000,"valid_to_ts":1900000000,)" +
           R"("content_hash":")" + hex32(rh) + R"(","source_byte_ranges":[[0,4]],"tokenizer_fingerprint":"tok",)" +
           R"("token_ids":[1,2,3,4],"byte_token_map":[[0,0]],"embedder_fingerprint":"none",)" +
           R"("representation_kind":"mongrel_kv","model_fingerprint":"mod","adapter_fingerprint":null,)" +
           R"("layer_set":[5,11,17,22,23],"shape":[4,5,2],"dtype":"int4_g32","quantization":"int4_g32",)" +
           R"("position_contract":"rope_delta","payload_reference":")" + ref + R"(","checksum":")" + hex32(cb) +
           R"(","enable_thinking":false,"captured_token_origin":)" + std::to_string(origin) + "}";
  };
  const std::vector<uint8_t> tiny_raw = {'t', 'e', 's', 't'};
  const auto fa22_bytes = read_all(conf / "positive/mkkv_v1_fa_plus_22_int4.mkkv");
  write_all(tmp.path / "fa22.mkkv", fa22_bytes);
  write_all(tmp.path / "fa22.raw", tiny_raw);
  write_text(tmp.path / "fa22.manifest.json", make_full_manifest(10u, "fa22.mkkv", tiny_raw, fa22_bytes));
  write_all(tmp.path / "mixed.mkkv", read_all(conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"));
  write_all(tmp.path / "bound.mkkv", read_all(conf / bb["page_path"].s));
  write_all(tmp.path / "bound.raw", read_all(conf / bb["raw_path"].s));
  {
    const auto raw_man = read_all(conf / bb["manifest_path"].s);
    std::string pretty;
    for (uint8_t b : raw_man) {
      pretty.push_back(static_cast<char>(b));
      if (b == ',' || b == '{') pretty += "\n  ";
    }
    write_text(tmp.path / "pretty.manifest.json", pretty);
    Policy p = bpol;
    p.allowed_dirs = {tmp.path};
    PageSpec ps;
    ps.path = "bound.mkkv";
    ps.manifest_path = "pretty.manifest.json";
    ps.raw_path = "bound.raw";
    CHECK(std::get<SparseMkkvHydration>(load_and_hydrate(p, bolt, {ps}, sys)).total_tokens == 4u);
  }
  write_text(tmp.path / "esc_dup.manifest.json", R"({"memory_id":1,"\u006demory_id":2})");
  write_text(tmp.path / "alias.manifest.json", R"({"vo_basis_sha256":"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420"})");
  {
    std::string huge = R"({"payload_reference":")";
    huge.append(4u * 1024u * 1024u + 16u, 'a');
    huge += R"("})";
    write_text(tmp.path / "huge.manifest.json", huge);
  }
  std::filesystem::create_symlink(outside.path / "secret.mkkv", tmp.path / "link.mkkv");
  std::filesystem::create_symlink(outside.path, tmp.path / "dirlink");
  CHECK(::mkfifo((tmp.path / "pipe.mkkv").c_str(), 0600) == 0);

  Policy tpol;
  tpol.allowed_dirs.push_back(tmp.path);
  for (const auto &hostile : {std::string("../secret.mkkv"), (outside.path / "secret.mkkv").string(),
                              std::string("link.mkkv"), std::string("dirlink/secret.mkkv"),
                              std::string("pipe.mkkv"), std::string("mixed.mkkv\0x", 12)}) {
    PageSpec hs;
    hs.path = hostile;
    CHECK_THROWS_KIND(load_and_hydrate(tpol, bolt, {hs}), ErrorKind::Security);
  }
  for (const char *bad_m : {"esc_dup.manifest.json", "alias.manifest.json"}) {
    PageSpec bm;
    bm.path = "mixed.mkkv";
    bm.manifest_path = bad_m;
    CHECK_THROWS_KIND(load_and_hydrate(tpol, bolt, {bm}), ErrorKind::Security);
  }
  {
    PageSpec hm;
    hm.path = "mixed.mkkv";
    hm.manifest_path = "huge.manifest.json";
    CHECK_THROWS_KIND(load_and_hydrate(tpol, bolt, {hm}), ErrorKind::Validation);
  }
  // Bound manifest declaring content_hash/checksum with missing .raw fails closed even without HMAC/require_checksum!
  {
    std::filesystem::copy_file(conf / "security/bound_page.manifest.json",
                               tmp.path / "missing_raw.manifest.json",
                               std::filesystem::copy_options::overwrite_existing);
    PageSpec mr;
    mr.path = "mixed.mkkv";
    mr.manifest_path = "missing_raw.manifest.json";
    CHECK_THROWS_KIND(load_and_hydrate(tpol, bolt, {mr}), ErrorKind::Security);
  }

  // Canonical <mongrelkv.h> strict manifest type/schema parity (zero hand-rolled JSON divergence!).
  {
    for (const auto &bad_json : {
             std::string(R"({"memory_id":"not_an_int"})"),
             std::string(R"({"token_ids":[1.5]})"),
             std::string(R"({"memory_id":1,"base_fingerprint":{"vo_basis_sha256":"0000000000000000000000000000000000000000000000000000000000000000"}})"),
         }) {
      write_text(tmp.path / "bad_canon.manifest.json", bad_json);
      PageSpec bm;
      bm.path = "mixed.mkkv";
      bm.manifest_path = "bad_canon.manifest.json";
      bool threw = false;
      try { static_cast<void>(load_and_hydrate(tpol, bolt, {bm})); }
      catch (const Error &e) {
        threw = true;
        CHECK(e.kind() == ErrorKind::Security || e.kind() == ErrorKind::Validation);
      }
      CHECK(threw);
    }
  }

  // Policy::from_knobs() HMAC_KEY_ENV and HMAC_KEY_FILE (0600, O_NOFOLLOW, mutual exclusion, require DIR)!
  {
    const std::string secret_var = "INFERD_TEST_MK_SECRET_KEY";
    auto clr_env = [&] {
      ::unsetenv("INFERD_MONGREL_KV_DIR");
      ::unsetenv("INFERD_MONGREL_KV_HMAC_KEY_ENV");
      ::unsetenv("INFERD_MONGREL_KV_HMAC_KEY_FILE");
      ::unsetenv(secret_var.c_str());
    };
    clr_env();
    // HMAC_KEY_ENV without DIR -> fail closed InvalidRequest!
    ::setenv("INFERD_MONGREL_KV_HMAC_KEY_ENV", secret_var.c_str(), 1);
    ::setenv(secret_var.c_str(), "super-secret-hmac", 1);
    CHECK_THROWS_KIND(Policy::from_knobs(), ErrorKind::InvalidRequest);
    // Valid DIR + HMAC_KEY_ENV -> populates hmac_key!
    ::setenv("INFERD_MONGREL_KV_DIR", tmp.path.c_str(), 1);
    {
      Policy kp = Policy::from_knobs();
      CHECK(kp.enabled() && kp.hmac_key.size() == 17u);
    }
    // Unset secret var -> Security error!
    ::unsetenv(secret_var.c_str());
    CHECK_THROWS_KIND(Policy::from_knobs(), ErrorKind::Security);
    // Invalid env identifier -> Security error!
    ::setenv("INFERD_MONGREL_KV_HMAC_KEY_ENV", "BAD-ENV-NAME", 1);
    CHECK_THROWS_KIND(Policy::from_knobs(), ErrorKind::Security);
    // Mutual exclusion with HMAC_KEY_FILE -> InvalidRequest!
    const auto kf = tmp.path / "hmac.key";
    write_text(kf, "file-secret-key\n");
    CHECK(::chmod(kf.c_str(), 0600) == 0);
    ::setenv("INFERD_MONGREL_KV_HMAC_KEY_ENV", secret_var.c_str(), 1);
    ::setenv(secret_var.c_str(), "super-secret-hmac", 1);
    ::setenv("INFERD_MONGREL_KV_HMAC_KEY_FILE", kf.c_str(), 1);
    CHECK_THROWS_KIND(Policy::from_knobs(), ErrorKind::InvalidRequest);
    // Valid 0600 HMAC_KEY_FILE -> loads key (stripping trailing newline)!
    ::unsetenv("INFERD_MONGREL_KV_HMAC_KEY_ENV");
    {
      Policy kp = Policy::from_knobs();
      CHECK(kp.hmac_key.size() == 15u && std::memcmp(kp.hmac_key.data(), "file-secret-key", 15u) == 0);
    }
    // World-readable 0644 HMAC_KEY_FILE -> Security error!
    CHECK(::chmod(kf.c_str(), 0644) == 0);
    CHECK_THROWS_KIND(Policy::from_knobs(), ErrorKind::Security);
    CHECK(::chmod(kf.c_str(), 0600) == 0);
    // Symlinked HMAC_KEY_FILE -> Security error!
    const auto kl = tmp.path / "hmac_link.key";
    std::filesystem::create_symlink(kf, kl);
    ::setenv("INFERD_MONGREL_KV_HMAC_KEY_FILE", kl.c_str(), 1);
    CHECK_THROWS_KIND(Policy::from_knobs(), ErrorKind::Security);
    clr_env();
  }

  // Composed MKKV pages with mismatched layer sets (fa_5_11_17_23 + fa_plus_22) must fail closed!
  {
    PageSpec a, b;
    a.path = "mixed.mkkv";
    b.path = "fa22.mkkv";
    CHECK_THROWS_KIND(load_and_hydrate(tpol, bolt, {a, b}), ErrorKind::Validation);
  }

  // TargetSpec::from_config_json: 60L Gemma-4-31B != 24L Bolt E4B; dense Qwen3 / looped Qwen4 -> Unsupported!
  {
    std::string g31 = R"({"model_type":"gemma4","num_hidden_layers":60,"num_key_value_heads":2,"num_global_key_value_heads":2,"head_dim":256,"global_head_dim":512,"layer_types":[)";
    for (int i = 0; i < 60; ++i) g31 += (i ? "," : "") + std::string((i % 6 == 5) ? "\"full_attention\"" : "\"sliding_attention\"");
    g31 += R"(]})";
    const auto t31 = TargetSpec::from_config_json(json::parse(g31), false, false, false);
    CHECK(t31.kind == TargetKind::HybridSparseAttention && t31.num_layers == 60u);
    PageSpec bp;
    bp.path = "mixed.mkkv";
    CHECK_THROWS_KIND(load_and_hydrate(tpol, t31, {bp}), ErrorKind::UnsupportedArchitecture);

    const auto dense_q = TargetSpec::from_config_json(json::parse(R"({"model_type":"qwen3","hidden_size":4096,"num_hidden_layers":36,"vocab_size":151936})"), true, false, false);
    CHECK(dense_q.kind == TargetKind::Unsupported);
    const auto looped_q4 = TargetSpec::from_config_json(
        json::parse(R"({"model_type":"qwen4_exp","hidden_size":2048,"num_hidden_layers":40,"num_key_value_heads":2,"head_dim":256,"indexer_head_dim":128,"indexer_compress_ratio":4,"hc_count":4,"ple_layer_ids":[2],"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"vocab_size":248320,"full_attention_interval":4})"),
        false, false, false, /*qsa_enabled=*/true, /*looped=*/true);
    CHECK(looped_q4.kind == TargetKind::Unsupported);
  }

  // Hybrid captured_token_origin != 0 & 4 envelope fingerprints mismatch fail closed!
  {
    const auto mraw = read_all(conf / "positive/mhsp_v1.mhsp");
    write_all(tmp.path / "h.mhsp", mraw);
    write_all(tmp.path / "h.raw", tiny_raw);
    write_text(tmp.path / "bad_origin.manifest.json", make_full_manifest(9u, "h.mhsp", tiny_raw, mraw));
    mk_mhsp_page_t mp{};
    CHECK(mk_mhsp_decode(mraw.data(), mraw.size(), &mp) == MK_OK);
    const TargetSpec mt = TargetSpec::from_mhsp_page(mp);
    const std::string bad_adp = (hex32(mp.envelope.adapter_fingerprint) == std::string(64, 'f'))
                                    ? std::string(64, '0')
                                    : std::string(64, 'f');
    mk_mhsp_page_free(&mp);
    PageSpec bo;
    bo.path = "h.mhsp";
    bo.manifest_path = "bad_origin.manifest.json";
    CHECK_THROWS_KIND(load_and_hydrate(tpol, mt, {bo}), ErrorKind::Security);
    Policy bad_env = tpol;
    bad_env.expected_adapter_fingerprint = bad_adp;
    PageSpec ok_h;
    ok_h.path = "h.mhsp";
    CHECK_THROWS_KIND(load_and_hydrate(bad_env, mt, {ok_h}), ErrorKind::Security);
  }

  // P_orig zero shift passes on fa_plus_22, non-zero shift fails closed
  PageSpec s0;
  s0.path = "fa22.mkkv";
  s0.pos_offset = 10u;
  CHECK(std::get<SparseMkkvHydration>(load_and_hydrate(tpol, bolt, {s0})).start_pos == 10u);
  PageSpec s1 = s0;
  s1.pos_offset = 14u;
  CHECK_THROWS_KIND(load_and_hydrate(tpol, bolt, {s1}), ErrorKind::Validation);

  // Cross-tenant composition fails closed
  PageSpec p1, p2;
  p1.path = "mixed.mkkv";
  p1.tenant_id = "t1";
  p2.path = "mixed.mkkv";
  p2.tenant_id = "t2";
  CHECK_THROWS_KIND(load_and_hydrate(tpol, bolt, {p1, p2}), ErrorKind::Security);

  // Normative §5 cache_salt_golden parity + embedded NUL rejection!
  if (vectors["security"].has("cache_salt_golden")) {
    const auto &csg = vectors["security"]["cache_salt_golden"];
    std::vector<std::string> shas;
    for (const auto &s : csg["page_sha256s"].a) shas.push_back(s.s);
    const auto tok = compute_isolation_token(
        csg["tenant_id"].s, shas, csg["system_prompt_sha256"].s,
        csg["base_fingerprint"].s, static_cast<uint32_t>(csg["pos_offset"].ll));
    CHECK(tok.isolation_key == csg["expected_salt"].s);
  }
  CHECK_THROWS_KIND(
      compute_isolation_token(std::string("bad\0t", 5), {"aa"}, std::nullopt, std::nullopt, 0u),
      ErrorKind::Security);
}

void test_arch_runtime_kv8_and_live_scheduler_spill_isolation(const std::filesystem::path &conf) {
  Policy pol;
  pol.allowed_dirs.push_back(conf);

  PageSpec chsp_sp, mhsp_sp, mkkv_sp;
  chsp_sp.path = "positive/chsp_v2_int8_g32.chsp";
  mhsp_sp.path = "positive/mhsp_v2_int8_g32.mhsp";
  mkkv_sp.path = "positive/mkkv_v2_mixed_l23q8_restq4.mkkv";
  for (const auto &t : {TargetSpec::bolt_e4b(), TargetSpec::muse_glimmer(), TargetSpec::qwen4_35b(),
                        TargetSpec::unsupported("Inkling-2-Mini"), TargetSpec::unsupported("NemoChonk"),
                        TargetSpec::unsupported("DeepSeek-V4.1")}) {
    CHECK_THROWS_KIND(load_and_hydrate(pol, t, {chsp_sp}), ErrorKind::UnsupportedArchitecture);
  }
  CHECK_THROWS_KIND(load_and_hydrate(pol, TargetSpec::bolt_e4b(core::Precision::I4), {mkkv_sp}),
                    ErrorKind::UnsupportedRuntime);
  const auto mraw = read_all(conf / mhsp_sp.path);
  mk_mhsp_page_t mpg{};
  CHECK(mk_mhsp_decode(mraw.data(), mraw.size(), &mpg) == MK_OK);
  const TargetSpec mhsp_bf16_st = TargetSpec::from_mhsp_page(mpg, core::Precision::I8, true);
  const TargetSpec mhsp_fp32_st = TargetSpec::from_mhsp_page(mpg, core::Precision::I8, false);
  mk_mhsp_page_free(&mpg);
  CHECK_THROWS_KIND(load_and_hydrate(pol, mhsp_bf16_st, {mhsp_sp}), ErrorKind::UnsupportedRuntime);

  std::vector<float> ring(64u * 4u, 0.0f);
  for (size_t s = 0; s < 64u; ++s) ring[s * 4u] = static_cast<float>(s * 10u);
  auto tail65 = extract_mhsp_raw_index_tail(ring.data(), ring.size(), 65u, 4u, 4u);
  CHECK(tail65.size() == 4u && tail65[0] == 0.0f);
  const int32_t sh[1] = {99};
  CHECK((trailing_ple_token_history(sh, 1u, 3u, 248044) == std::vector<int64_t>{248044, 99}));
  const float ov = 70000.0f;
  CHECK_THROWS_KIND(narrow_f32_checked(&ov, 1u, true), ErrorKind::Validation);

  // 8-bit KV8 paged packing + PagedWindow kAbsentBlock + overflow guard + hybrid finiteness + rollback floor + scrub!
  auto h_kv8 = load_and_hydrate(pol, TargetSpec::bolt_e4b(core::Precision::I8), {mkkv_sp});
  const auto &mkkv = std::get<SparseMkkvHydration>(h_kv8);
  InferdPagedKvPool pool;
  {
    SparseMkkvHydration ov_plan = mkkv;
    ov_plan.start_pos = std::numeric_limits<uint32_t>::max() - 1u;
    ov_plan.total_tokens = 4u;
    CHECK_THROWS_KIND(pool.inject_sparse(TargetSpec::bolt_e4b(core::Precision::I8), ov_plan, KV_BLOCK),
                      ErrorKind::Validation);
  }
  pool.inject_sparse(TargetSpec::bolt_e4b(core::Precision::I8), mkkv, KV_BLOCK);
  CHECK(pool.layers().size() == 24u && pool.injected_prefix_tokens() == 4u);
  for (uint16_t lid = 0; lid < 24u; ++lid) {
    const auto &l = pool.layers()[lid];
    if (mk_mkkv_is_global_layer(lid)) {
      CHECK(l.kind == core::CacheKind::PagedKV && l.prec == core::Precision::I8);
      CHECK(!l.k_i8.empty() && !l.k_scales.empty() && l.block_table[0] == 0);
      if (lid == 5u) {
        const float s0 = l.k_scales[0];
        float max_err = 0.0f;
        for (size_t d = 0; d < l.head_dim; ++d) {
          max_err = std::max(max_err, std::fabs(static_cast<float>(l.k_i8[d]) * s0 - mkkv.layers[0].k_htd[d]));
        }
        CHECK(max_err < 0.05f);
      }
    } else {
      CHECK(l.kind == core::CacheKind::PagedWindow);
      CHECK(l.block_table.size() == 1u && l.block_table[0] == kAbsentBlock);
      CHECK(l.k_i8.empty() && l.k_scales.empty());
    }
  }
  CHECK_THROWS_KIND(pool.append_suffix_token(2u, 1.0f), ErrorKind::Validation);
  pool.append_suffix_token(4u, 5.0f);
  pool.append_suffix_token(5u, 6.0f);
  CHECK(pool.committed_tokens() == 6u);
  CHECK(pool.rollback_to(0u) == 4u);
  CHECK(pool.committed_tokens() == 4u);

  // Full finiteness guard on inject_mhsp!
  auto h_mhsp = std::get<Qwen4MhspHydration>(load_and_hydrate(pol, mhsp_fp32_st, {mhsp_sp}));
  pool.inject_mhsp(h_mhsp);
  {
    auto bad_q = h_mhsp;
    bad_q.qsa_layers[0].k_htd[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK_THROWS_KIND(pool.inject_mhsp(bad_q), ErrorKind::Validation);
    auto bad_ple = h_mhsp;
    bad_ple.ple_conv[0] = std::numeric_limits<float>::infinity();
    CHECK_THROWS_KIND(pool.inject_mhsp(bad_ple), ErrorKind::Validation);
  }
  pool.scrub();
  CHECK(pool.layers().empty() && !pool.mhsp().has_value());

  // LIVE inferd Scheduler + SpillTier isolation test!
  TempDir spill_tmp;
  StubBackend backend;
  SpillStubModel mock_model(/*slots=*/4, /*blocks=*/16);
  SpillTier spill(mock_model, nullptr, spill_tmp.path.string(), 1.0, "test-model-id");
  std::vector<Event> events;
  Scheduler sched(mock_model, backend, /*max_running=*/2, /*step_tokens=*/256);
  sched.emit = [&](Event e) { events.push_back(std::move(e)); };
  sched.spill = &spill;

  Request bad_ctx;
  bad_ctx.id = 1;
  bad_ctx.prompt.assign(64, 7);
  bad_ctx.mongrel_kv = true;
  bad_ctx.mongrel_kv_prefix_tokens = 4;
  bad_ctx.mongrel_kv_salt = mkkv.isolation.isolation_key;
  bad_ctx.ctx_name = "shared-ctx";
  bad_ctx.prefill_only = true;
  CHECK(!sched.invalid(bad_ctx).empty());

  Request bad_sess = bad_ctx;
  bad_sess.ctx_name.clear();
  bad_sess.prefill_only = false;
  bad_sess.session = "agent-1";
  CHECK(!sched.invalid(bad_sess).empty());

  Request bad_salt = bad_sess;
  bad_salt.session.clear();
  bad_salt.mongrel_kv_salt = "not-isolated";
  CHECK(!sched.invalid(bad_salt).empty());
  Request bad_salt_hex = bad_salt;
  bad_salt_hex.mongrel_kv_salt = "mongrelkv:" + std::string(64, 'Z');
  CHECK(!sched.invalid(bad_salt_hex).empty());

  std::vector<int> shared_tokens(KV_BLOCK * 2 + 4, 42);
  int b0 = sched.alloc_block(), b1 = sched.alloc_block();
  CHECK(b0 >= 0 && b1 >= 0);
  int n0 = sched.cache.insert(-1, shared_tokens.data(), b0);
  sched.block_ref[b0]++;
  int n1 = sched.cache.insert(n0, shared_tokens.data() + KV_BLOCK, b1);
  sched.block_ref[b1]++;
  sched.cache.nodes[n1].snapshot = sched.free_slots.back();
  sched.free_slots.pop_back();
  sched.snapshot_count++;
  CHECK(sched.spill_chain(n1, 1));
  spill.wait_all();
  spill.poll();
  const size_t spilled_before = spill.n_spilled;
  const size_t restored_before = spill.n_restored;
  CHECK(spilled_before >= 1u);

  Request mk_req;
  mk_req.id = 100;
  mk_req.prompt = shared_tokens;
  mk_req.max_tokens = 4;
  mk_req.mongrel_kv = true;
  mk_req.mongrel_kv_prefix_tokens = 4;
  mk_req.mongrel_kv_salt = mkkv.isolation.isolation_key;
  MongrelKvPageSpec mps;
  mps.path = mkkv_sp.path;
  mk_req.mongrel_kv_pages.push_back(mps);
  CHECK(sched.invalid(mk_req).empty());
  // Without hydrator wired, Scheduler::admit fails closed cleanly!
  {
    Scheduler no_hyd_sched(mock_model, backend, 2, 256);
    std::vector<Event> nh_ev;
    no_hyd_sched.emit = [&](Event e) { nh_ev.push_back(std::move(e)); };
    no_hyd_sched.submit(mk_req);
    std::vector<std::pair<int, int>> nr;
    std::vector<int> nz;
    no_hyd_sched.admit(nr, nz);
    CHECK(no_hyd_sched.running.empty() && !nh_ev.empty() && nh_ev.back().done &&
          nh_ev.back().reason.find("unsupported_mongrel_kv_runtime") != std::string::npos);
  }

  // With hydrator wired on SpillStubModel, Scheduler::admit skips PrefixCache & SpillTier, advances computed/cached,
  // and fails closed on preemption!
  sched.mongrel_kv_hydrate = [&](Scheduler::Seq &seq, Model &, int &end_pos, std::vector<int> &ptoks) -> std::string {
    CHECK(!seq.blocks.empty() && seq.slot >= 0);
    end_pos = 4;
    ptoks.assign(4, 0);
    return "";
  };
  CHECK(sched.stats_json().find("\"mongrel_kv\":true") != std::string::npos);
  sched.submit(mk_req);

  std::vector<std::pair<int, int>> restores;
  std::vector<int> zeros;
  sched.admit(restores, zeros);
  CHECK(sched.running.size() == 1u);
  const auto &running_mk = sched.running[0];
  CHECK(running_mk.cached == 4 && running_mk.computed == 4 && !running_mk.blocks.empty());
  CHECK(running_mk.req.no_cache && !running_mk.req.gen_snap && running_mk.snap_pts.empty());
  CHECK(restores.empty() && zeros.empty());
  CHECK(spill.n_spilled == spilled_before && spill.n_restored == restored_before);

  sched.preempt(0);
  CHECK(sched.running.empty());
  CHECK(!events.empty() && events.back().done &&
        events.back().reason.find("MongrelKV") != std::string::npos);

  // LIVE end-to-end Metal CacheView + sched_srv::engine JSON-lines socket hydration tests (MKKV KV8 + MHSP QSA/GDN/PLE)!
  {
    struct MultiLayerCacheModel : StubModel {
      int num_blocks = 0;
      std::vector<std::vector<char>> data_bufs, scale_bufs;
      std::vector<int> observed_ctx0;
      MultiLayerCacheModel(core::CacheLayout lay, int slots, int blocks)
          : StubModel(slots, blocks, /*max_seqs=*/2, /*vocab=*/2048,
                      [](int, int, std::string &) { return 1; }),
            num_blocks(blocks) {
        L = std::move(lay);
        data_bufs.resize(L.specs.size());
        scale_bufs.resize(L.specs.size());
        const size_t ns = static_cast<size_t>(blocks) * KV_BLOCK;
        for (size_t i = 0; i < L.specs.size(); ++i) {
          const auto &c = L.specs[i];
          if (c.paged()) {
            data_bufs[i].assign(static_cast<size_t>(c.planes) * ns * c.row_bytes(), 0x5A);
            if (c.scales) scale_bufs[i].assign(static_cast<size_t>(c.planes) * ns * 4u, 0x5A);
          } else {
            data_bufs[i].assign(static_cast<size_t>(slots) * c.per_slot, 0x5A);
          }
        }
      }
      void block_regions(int b, const core::RegionFn &f) override {
        const size_t ns = static_cast<size_t>(num_blocks) * KV_BLOCK;
        L.walk_block(b, ns, [&](int s, bool sc, size_t off, size_t n) {
          f((sc ? scale_bufs[s] : data_bufs[s]).data() + off, n);
        });
      }
      void slot_regions(int s, const core::RegionFn &f) override {
        L.walk_slot(s, [&](int i, size_t off, size_t n) { f(data_bufs[i].data() + off, n); });
      }
      int set_batch(const core::StepHost &h) override {
        for (int c0 : h.seq_ctx0) observed_ctx0.push_back(c0);
        return StubModel::set_batch(h);
      }
    };

    // 1a. Sparse global-only MKKV MUST fail closed on Metal CacheView/Scheduler (no PagedWindow swa_min masking yet)!
    core::CacheLayout bolt_lay;
    int pool_i = 0;
    for (int l = 0; l < 24; ++l) {
      const bool glob = mk_mkkv_is_global_layer(static_cast<uint16_t>(l)) != 0;
      for (int side = 0; side < 2; ++side) {
        core::CacheSpec c;
        c.kind = glob ? core::CacheKind::PagedKV : core::CacheKind::PagedWindow;
        c.layer = l;
        c.name = "L" + std::to_string(l) + (side ? ".v" : ".k");
        c.pool = pool_i;
        c.side = side;
        c.planes = 2;
        c.row_elems = glob ? 512 : 256;
        c.prec = core::Precision::I8;
        c.scales = true;
        bolt_lay.specs.push_back(c);
      }
      ++pool_i;
    }
    MultiLayerCacheModel bolt_m(bolt_lay, 2, 8);
    Scheduler bolt_sch(bolt_m, backend, 2, 256);
    bolt_sch.mongrel_kv_hydrate = make_scheduler_hydrator(pol, TargetSpec::bolt_e4b(core::Precision::I8));
    std::mutex mu;
    std::atomic<bool> stop{false};
    auto eng = sched_srv::engine(bolt_sch, 2048, mu, stop, 1 << 20, 1 << 20);
    std::vector<Event> b_ev;
    bolt_sch.emit = [&](const Event &e) { b_ev.push_back(e); };
    const std::string sparse_line =
        "{\"op\":\"gen\",\"id\":6,\"tokens\":[10,11,12],\"max_tokens\":1,\"no_cache\":1,"
        "\"mongrel_kv\":1,\"mongrel_kv_prefix_tokens\":4,\"mongrel_kv_salt\":\"" + mkkv.isolation.isolation_key +
        "\",\"mongrel_kv_pages\":[{\"path\":\"" + mkkv_sp.path + "\"}]}";
    srv::In sparse_in;
    CHECK(sched_srv::prep_line(sparse_line, sparse_in));
    srv::Tok dummy_tok;
    CHECK(eng.op(sparse_in, dummy_tok));
    bolt_sch.step();
    CHECK(bolt_sch.running.empty() && !b_ev.empty() && b_ev.back().done &&
          b_ev.back().reason.find("unsupported_mongrel_kv_runtime") != std::string::npos);

    // 1b. Full 24-layer Bolt E4B MKKV (MK_SCOPE_FULL_0_23, zero unpopulated SWA) hydrates BOTH PagedKV & PagedWindow KV8 live!
    TempDir full_dir;
    std::vector<std::vector<float>> f_k(24), f_v(24);
    std::vector<mk_mkkv_layer_input_t> finp(24);
    for (int l = 0; l < 24; ++l) {
      const bool glob = mk_mkkv_is_global_layer(static_cast<uint16_t>(l)) != 0;
      const uint16_t hd = glob ? 512u : 256u;
      const size_t ne = size_t{4} * 2u * hd;
      f_k[l].resize(ne); f_v[l].resize(ne);
      for (size_t i = 0; i < ne; ++i) {
        f_k[l][i] = static_cast<float>(static_cast<int>((i + static_cast<size_t>(l)) % 17) - 8) * 0.25f;
        f_v[l][i] = static_cast<float>(static_cast<int>((i + static_cast<size_t>(l)) % 11) - 5) * 0.25f;
      }
      finp[l] = mk_mkkv_layer_input_t{static_cast<uint16_t>(l), hd, static_cast<uint8_t>(glob ? 1 : 0),
                                      MK_MKKV_QUANT_BF16, f_k[l].data(), f_v[l].data()};
    }
    uint8_t *full_bytes = nullptr;
    size_t full_len = 0u;
    CHECK(mk_mkkv_encode_v1(MK_SCOPE_FULL_0_23, MK_MKKV_QUANT_BF16, 4u, 2u, finp.data(), 24u, 1, &full_bytes, &full_len) == MK_OK);
    write_all(full_dir.path / "full24.mkkv", std::vector<uint8_t>(full_bytes, full_bytes + full_len));
    std::free(full_bytes);
    Policy full_pol;
    full_pol.allowed_dirs.push_back(full_dir.path);
    PageSpec full_sp;
    full_sp.path = "full24.mkkv";
    const auto full_hyd = std::get<SparseMkkvHydration>(
        load_and_hydrate(full_pol, TargetSpec::bolt_e4b(core::Precision::I8), {full_sp}));
    CHECK(full_hyd.unpopulated_swa_layers.empty());
    bolt_sch.mongrel_kv_hydrate = make_scheduler_hydrator(full_pol, TargetSpec::bolt_e4b(core::Precision::I8));
    b_ev.clear();
    const std::string line =
        "{\"op\":\"gen\",\"id\":7,\"tokens\":[10,11,12],\"max_tokens\":1,\"no_cache\":1,"
        "\"mongrel_kv\":1,\"mongrel_kv_prefix_tokens\":4,\"mongrel_kv_salt\":\"" + full_hyd.isolation.isolation_key +
        "\",\"mongrel_kv_pages\":[{\"path\":\"full24.mkkv\"}]}";
    srv::In in_msg;
    CHECK(sched_srv::prep_line(line, in_msg));
    CHECK(eng.op(in_msg, dummy_tok));
    bolt_sch.step();
    CHECK(!bolt_m.observed_ctx0.empty() && bolt_m.observed_ctx0[0] == 4);
    CHECK(bolt_sch.running.empty() || !bolt_sch.running[0].spec_ok);
    // Verify BOTH global layer 5 (PagedKV) AND local layer 0 (PagedWindow) were KV8-hydrated in block_regions!
    auto check_layer_kv8 = [&](size_t spec_idx, size_t hd, const std::vector<float> &exp_htd) {
      bool ok = false;
      for (int blk = 0; blk < 8; ++blk) {
        const float sc = reinterpret_cast<const float *>(bolt_m.scale_bufs[spec_idx].data())[static_cast<size_t>(blk) * KV_BLOCK];
        if (sc > 0.0f && sc < 100.0f) {
          const int8_t *qrow = reinterpret_cast<const int8_t *>(bolt_m.data_bufs[spec_idx].data()) +
                               static_cast<size_t>(blk) * KV_BLOCK * hd;
          float merr = 0.0f;
          for (size_t d = 0; d < hd; ++d) merr = std::max(merr, std::fabs(qrow[d] * sc - exp_htd[d]));
          if (merr < 0.05f) { ok = true; break; }
        }
      }
      return ok;
    };
    CHECK(check_layer_kv8(0u, 256u, full_hyd.layers[0].k_htd));
    CHECK(check_layer_kv8(5u * 2u, 512u, full_hyd.layers[5].k_htd));

    // 2. Live Qwen4 MHSP via sched_srv::engine -> Scheduler::admit -> CacheView (PagedKV + PagedIndex qsa_chunks + SlotRecurrent GDN conv/FP32 ssm + SlotFixed ple)!
    core::CacheLayout q4_lay;
    {
      core::CacheSpec ksp, vsp, qk, qv, ple_s, conv_s, ssm_s;
      ksp.kind = core::CacheKind::PagedKV; ksp.layer = static_cast<int>(h_mhsp.qsa_layers[0].layer_id); ksp.name = "L0.k"; ksp.pool = 0; ksp.side = 0;
      ksp.planes = mhsp_fp32_st.num_kv_heads; ksp.row_elems = mhsp_fp32_st.global_head_dim; ksp.prec = core::Precision::BF16;
      vsp = ksp; vsp.name = "L0.v"; vsp.side = 1;
      qk.kind = core::CacheKind::PagedIndex; qk.layer = -1; qk.name = "qsa0.k"; qk.pool = 1; qk.side = 0;
      qk.planes = mhsp_fp32_st.num_kv_heads; qk.row_elems = mhsp_fp32_st.global_head_dim; qk.prec = core::Precision::BF16;
      qv = qk; qv.name = "qsa0.v"; qv.side = 1;
      ple_s.kind = core::CacheKind::SlotFixed; ple_s.layer = -1; ple_s.name = "ple";
      ple_s.per_slot = std::max<size_t>(h_mhsp.ple_conv.size() * 2u, 64u);
      conv_s.kind = core::CacheKind::SlotRecurrent; conv_s.layer = static_cast<int>(h_mhsp.gdn_layers[0].layer_id); conv_s.name = "gdn1.conv";
      conv_s.per_slot = h_mhsp.gdn_layers[0].conv_state.size() * 2u;
      ssm_s.kind = core::CacheKind::SlotRecurrent; ssm_s.layer = static_cast<int>(h_mhsp.gdn_layers[0].layer_id); ssm_s.name = "gdn1.ssm";
      ssm_s.per_slot = h_mhsp.gdn_layers[0].recurrent_state.size() * 4u;
      q4_lay.specs = {ksp, vsp, qk, qv, ple_s, conv_s, ssm_s};
    }
    const std::vector<std::pair<int, size_t>> qsa_ch = {{0, 0u}, {1, 0u}}; // raw in plane 0, pooled in plane 1
    MultiLayerCacheModel q4_m(q4_lay, 2, 8);
    Scheduler q4_sch(q4_m, backend, 2, 256);
    TargetSpec mhsp_bf16_kv = mhsp_fp32_st;
    mhsp_bf16_kv.kv_prec = core::Precision::BF16;
    q4_sch.mongrel_kv_hydrate = make_scheduler_hydrator(pol, mhsp_bf16_kv, qsa_ch, static_cast<int>(mhsp_bf16_kv.idx_kpool));
    auto q4_eng = sched_srv::engine(q4_sch, 2048, mu, stop, 1 << 20, 1 << 20);
    std::vector<Event> q4_ev;
    q4_sch.emit = [&](const Event &e) { q4_ev.push_back(e); };
    const std::string q4_line =
        "{\"op\":\"gen\",\"id\":8,\"tokens\":[5,6],\"max_tokens\":1,\"no_cache\":1,"
        "\"mongrel_kv\":1,\"mongrel_kv_prefix_tokens\":" + std::to_string(h_mhsp.n_pos) +
        ",\"mongrel_kv_salt\":\"" + h_mhsp.isolation.isolation_key +
        "\",\"mongrel_kv_pages\":[{\"path\":\"" + mhsp_sp.path + "\"}]}";
    srv::In q4_in;
    CHECK(sched_srv::prep_line(q4_line, q4_in));
    CHECK(q4_eng.op(q4_in, dummy_tok));
    q4_sch.step();
    CHECK(!q4_m.observed_ctx0.empty() && q4_m.observed_ctx0[0] == static_cast<int>(h_mhsp.n_pos));
    // Verify GDN FP32 recurrent state landed bit-exact in SlotRecurrent gdn0.ssm!
    const size_t ssm_bytes = h_mhsp.gdn_layers[0].recurrent_state.size() * 4u;
    bool ssm_exact = false;
    for (int sl = 0; sl < 2; ++sl) {
      if (std::memcmp(q4_m.data_bufs[6].data() + static_cast<size_t>(sl) * ssm_bytes,
                      h_mhsp.gdn_layers[0].recurrent_state.data(), ssm_bytes) == 0) {
        ssm_exact = true;
        break;
      }
    }
    CHECK(ssm_exact);
    // Verify pooled indexer keys landed in PagedIndex qsa0.k plane 1!
    if (!h_mhsp.qsa_layers[0].pooled_index_keys.empty()) {
      auto exp_pool = narrow_f32_checked(h_mhsp.qsa_layers[0].pooled_index_keys.data(),
                                         h_mhsp.idx_hd, false);
      bool pool_exact = false;
      const size_t plane_stride = static_cast<size_t>(8) * KV_BLOCK * mhsp_bf16_kv.global_head_dim * 2u;
      for (int blk = 0; blk < 8; ++blk) {
        const char *p = q4_m.data_bufs[2].data() + plane_stride +
                        static_cast<size_t>(blk) * KV_BLOCK * mhsp_bf16_kv.global_head_dim * 2u;
        if (std::memcmp(p, exp_pool.data(), exp_pool.size() * 2u) == 0) { pool_exact = true; break; }
      }
      CHECK(pool_exact);
    }

    // 3. Atomic salt-mismatch check:
    //    (a) Direct load_and_hydrate_into_cache_view fails BEFORE mutating a single byte (100% 0x5A).
    //    (b) Live Scheduler::admit F2 error path scrubs the failed request's allocated slot & blocks to 0x00
    //        before returning them to free pools while leaving all other slots/blocks untouched (0x5A)!
    MultiLayerCacheModel q4_clean(q4_lay, 2, 8);
    for (auto &buf : q4_clean.data_bufs) std::fill(buf.begin(), buf.end(), static_cast<char>(0x5A));
    const std::string bad_salt = "mongrelkv:" + std::string(64, '0');
    {
      int dummy_end = 0;
      std::vector<int> dummy_toks;
      std::vector<int> blk0 = {0};
      CHECK_THROWS_KIND(
          load_and_hydrate_into_cache_view(pol, mhsp_bf16_kv, {mhsp_sp}, std::nullopt, bad_salt,
                                           q4_clean, blk0, 0, &qsa_ch, static_cast<int>(mhsp_bf16_kv.idx_kpool),
                                           dummy_end, dummy_toks),
          ErrorKind::Security);
      for (const auto &buf : q4_clean.data_bufs) {
        for (char b : buf) CHECK(b == static_cast<char>(0x5A));
      }
    }
    Scheduler q4_bad_sch(q4_clean, backend, 2, 256);
    q4_bad_sch.mongrel_kv_hydrate = make_scheduler_hydrator(pol, mhsp_bf16_kv, qsa_ch, static_cast<int>(mhsp_bf16_kv.idx_kpool));
    auto q4_bad_eng = sched_srv::engine(q4_bad_sch, 2048, mu, stop, 1 << 20, 1 << 20);
    std::vector<Event> q4_bad_ev;
    q4_bad_sch.emit = [&](const Event &e) { q4_bad_ev.push_back(e); };
    const std::string q4_bad_line =
        "{\"op\":\"gen\",\"id\":9,\"tokens\":[5,6],\"max_tokens\":1,\"no_cache\":1,"
        "\"mongrel_kv\":1,\"mongrel_kv_prefix_tokens\":" + std::to_string(h_mhsp.n_pos) +
        ",\"mongrel_kv_salt\":\"" + bad_salt +
        "\",\"mongrel_kv_pages\":[{\"path\":\"" + mhsp_sp.path + "\"}]}";
    srv::In q4_bad_in;
    CHECK(sched_srv::prep_line(q4_bad_line, q4_bad_in));
    CHECK(q4_bad_eng.op(q4_bad_in, dummy_tok));
    const int failed_slot = q4_bad_sch.free_slots.back();
    const int untouched_slot = 1 - failed_slot;
    q4_bad_sch.step();
    CHECK(!q4_bad_ev.empty() && q4_bad_ev[0].done && q4_bad_ev[0].reason.find("isolation salt mismatch") != std::string::npos);
    // Other slots/blocks stay 0x5A; failed request's allocated slot/blocks were F2-scrubbed to 0x00!
    for (const auto &buf : q4_clean.data_bufs) {
      for (char b : buf) CHECK(b == static_cast<char>(0x5A) || b == static_cast<char>(0x00));
    }
    // Untouched slot must remain 100% 0x5A.
    q4_clean.slot_regions(untouched_slot, [](char *p, size_t n) {
      for (size_t i = 0; i < n; ++i) CHECK(p[i] == static_cast<char>(0x5A));
    });
    // Failed request's allocated slot must be 100% F2-scrubbed to 0x00.
    q4_clean.slot_regions(failed_slot, [](char *p, size_t n) {
      for (size_t i = 0; i < n; ++i) CHECK(p[i] == static_cast<char>(0x00));
    });

    // 3b. Multi-slot concurrency regression test: pending snapshot slot queued in restores MUST NOT be
    //     evicted and overwritten by synchronous MongrelKV hydration of a subsequent request in the same admit()!
    {
      struct SnapshotGuardModel : MultiLayerCacheModel {
        int watched_slot = -1;
        size_t ssm_spec_idx = 6;
        size_t ssm_slot_bytes = 0;
        bool saw_watched_copy = false;
        bool watched_intact = true;
        using MultiLayerCacheModel::MultiLayerCacheModel;
        void copy_slot(ops::StepRecorder &, int src, int dst) override {
          const size_t n = ssm_slot_bytes;
          if (src == watched_slot && n > 0u) {
            saw_watched_copy = true;
            const char *p = data_bufs[ssm_spec_idx].data() + static_cast<size_t>(src) * n;
            for (size_t i = 0; i < n; ++i) {
              if (p[i] != static_cast<char>(0x3C)) { watched_intact = false; break; }
            }
          }
          if (src >= 0 && dst >= 0 && n > 0u) {
            std::memcpy(data_bufs[ssm_spec_idx].data() + static_cast<size_t>(dst) * n,
                        data_bufs[ssm_spec_idx].data() + static_cast<size_t>(src) * n, n);
          }
        }
      };

      SnapshotGuardModel q4_conc(q4_lay, /*slots=*/2, /*blocks=*/16);
      q4_conc.ssm_slot_bytes = ssm_bytes;
      Scheduler q4_csch(q4_conc, backend, /*slots=*/2, 256);
      q4_csch.mongrel_kv_hydrate = make_scheduler_hydrator(pol, mhsp_bf16_kv, qsa_ch, static_cast<int>(mhsp_bf16_kv.idx_kpool));
      std::vector<Event> c_ev;
      q4_csch.emit = [&](const Event &e) { c_ev.push_back(e); };

      // Step 1: prime one KV_BLOCK-long prefix snapshot holding 1 of the 2 slots (leaving 1 free slot).
      Request prime;
      prime.id = 100;
      prime.prompt.assign(KV_BLOCK, 11);
      prime.prefill_only = true;
      prime.max_tokens = 1;
      q4_csch.submit(std::move(prime));
      for (int it = 0; it < 4 && (!q4_csch.running.empty() || !q4_csch.waiting.empty()); ++it) q4_csch.step();

      int snap_slot = -1;
      for (const auto &[nid, node] : q4_csch.cache.nodes) {
        if (node.snapshot >= 0) { snap_slot = node.snapshot; break; }
      }
      CHECK(snap_slot >= 0);
      CHECK(q4_csch.free_slots.size() == 1u);
      // Paint sentinel 0x3C into the cached snapshot slot so any premature overwrite by MongrelKV is detected!
      std::memset(q4_conc.data_bufs[6].data() + static_cast<size_t>(snap_slot) * ssm_bytes, 0x3C, ssm_bytes);
      q4_conc.watched_slot = snap_slot;
      c_ev.clear();

      // Step 2: submit standard request A (hits cached snapshot, consumes last free slot) followed by
      //         MongrelKV request B in the SAME step. Without pending_nodes protection, B evicts snap_slot
      //         and synchronously overwrites 0x3C before A's copy_slot executes!
      Request req_a;
      req_a.id = 101;
      req_a.prompt.assign(KV_BLOCK, 11);
      req_a.prompt.push_back(21);
      req_a.prompt.push_back(22);
      req_a.max_tokens = 1;
      q4_csch.submit(std::move(req_a));

      Request req_b;
      req_b.id = 102;
      req_b.prompt = {5, 6};
      req_b.max_tokens = 1;
      req_b.no_cache = true;
      req_b.mongrel_kv = true;
      req_b.mongrel_kv_prefix_tokens = static_cast<int>(h_mhsp.n_pos);
      req_b.mongrel_kv_salt = h_mhsp.isolation.isolation_key;
      MongrelKvPageSpec mks;
      mks.path = mhsp_sp.path;
      req_b.mongrel_kv_pages.push_back(mks);
      q4_csch.submit(std::move(req_b));

      q4_csch.step();
      CHECK(q4_conc.saw_watched_copy);
      CHECK(q4_conc.watched_intact);
      // B must have waited cleanly rather than stealing A's pending snapshot slot; finish remaining steps.
      for (int it = 0; it < 6 && (!q4_csch.running.empty() || !q4_csch.waiting.empty()); ++it) q4_csch.step();
      bool done_a = false, done_b = false;
      for (const auto &e : c_ev) {
        if (e.done && e.id == 101) { CHECK(e.reason.rfind("error:", 0) != 0); done_a = true; }
        if (e.done && e.id == 102) { CHECK(e.reason.rfind("error:", 0) != 0); done_b = true; }
      }
      CHECK(done_a && done_b);

      // 0-token MongrelKV preemption MUST also fail closed (never re-queue into waiting)!
      c_ev.clear();
      Scheduler::Seq zseq;
      zseq.req.id = 103;
      zseq.req.mongrel_kv = true;
      zseq.req.mongrel_kv_prefix_tokens = 0;
      zseq.req.prompt = {5, 6};
      zseq.tokens = {5, 6};
      zseq.slot = q4_csch.free_slots.back();
      q4_csch.free_slots.pop_back();
      q4_csch.running.push_back(std::move(zseq));
      q4_csch.preempt(0);
      CHECK(q4_csch.running.empty() && q4_csch.waiting.empty());
      CHECK(!c_ev.empty() && c_ev.back().done && c_ev.back().id == 103 &&
            c_ev.back().reason.find("cannot be preempted") != std::string::npos);
    }

    // 4. MHSP manifest-only base_fingerprint & system_prompt_sha256 fallback in isolation salt + CHSP geometry mismatch!
    TempDir iso_dir;
    const auto mhsp_raw = read_all(conf / mhsp_sp.path);
    mk_hybrid_envelope_t iso_env{};
    CHECK(mk_hybrid_envelope_decode(mhsp_raw.data(), mhsp_raw.size(), &iso_env) == MK_OK);
    const std::vector<uint8_t> iso_raw = {'q', '4', 'o', 'k'};
    write_all(iso_dir.path / "q4.mhsp", mhsp_raw);
    write_all(iso_dir.path / "q4.raw", iso_raw);
    uint8_t iso_rh[MK_SHA256_BYTES], iso_cb[MK_SHA256_BYTES];
    mk_sha256(iso_raw.data(), iso_raw.size(), iso_rh);
    CHECK(mk_combined_page_checksum(iso_raw.data(), iso_raw.size(), mhsp_raw.data(), mhsp_raw.size(), iso_cb) == MK_OK);
    const std::string fp_hex(64, 'a');
    const std::string sys_hex(64, 'b');
    const std::string man_json =
        std::string(R"({"memory_id":1,"revision_id":1,"parent_id":null,"lineage_id":1,"principal_scope":[1,1],)") +
        R"("policy_generation":1,"transaction_generation":1,"valid_from_ts":1700000000,"valid_to_ts":1900000000,)" +
        R"("content_hash":")" + hex32(iso_rh) + R"(","source_byte_ranges":[[0,4]],"tokenizer_fingerprint":")" +
        hex32(iso_env.tokenizer_fingerprint) + R"(","token_ids":[1,2,3,4],"byte_token_map":[[0,0]],"embedder_fingerprint":"none",)" +
        R"("representation_kind":"mongrel_kv","model_fingerprint":")" + hex32(iso_env.model_fingerprint) +
        R"(","adapter_fingerprint":null,"layer_set":[0,1],"shape":[4,2,2],"dtype":"f16","quantization":"f16",)" +
        R"("position_contract":"hybrid_state","payload_reference":"q4.mhsp","checksum":")" + hex32(iso_cb) +
        R"(","enable_thinking":false,"captured_token_origin":0,"system_prompt_sha256":")" + sys_hex +
        R"(","base_fingerprint":{"schema":"mindfall.base_vo_fingerprint.v1","vo_basis_sha256":")" + fp_hex + R"("}})";
    write_all(iso_dir.path / "q4.mhsp.manifest.json", std::vector<uint8_t>(man_json.begin(), man_json.end()));
    Policy iso_pol;
    iso_pol.allowed_dirs.push_back(iso_dir.path);
    PageSpec iso_sp;
    iso_sp.path = "q4.mhsp";
    iso_sp.raw_path = "q4.raw";
    const auto h_iso = std::get<Qwen4MhspHydration>(load_and_hydrate(iso_pol, mhsp_fp32_st, {iso_sp}));
    const auto exp_iso = compute_isolation_token(
        std::nullopt, {sha256_hex(mhsp_raw.data(), mhsp_raw.size())}, sys_hex, fp_hex, 0u);
    CHECK(h_iso.isolation.isolation_key == exp_iso.isolation_key);

    // Pass 2: expired & future manifests fail closed by default; <path>.raw sidecar auto-discovered cleanly!
    {
      TempDir win_dir;
      write_all(win_dir.path / "q4.mhsp", mhsp_raw);
      write_all(win_dir.path / "q4.mhsp.raw", iso_raw);
      auto make_win_man = [&](const char *vf, const char *vt) {
        return std::string(R"({"memory_id":1,"revision_id":1,"parent_id":null,"lineage_id":1,"principal_scope":[1,1],)") +
               R"("policy_generation":1,"transaction_generation":1,"valid_from_ts":)" + vf + R"(,"valid_to_ts":)" + vt +
               R"(,"content_hash":")" + hex32(iso_rh) + R"(","source_byte_ranges":[[0,4]],"tokenizer_fingerprint":")" +
               hex32(iso_env.tokenizer_fingerprint) + R"(","token_ids":[1,2,3,4],"byte_token_map":[[0,0]],"embedder_fingerprint":"none",)" +
               R"("representation_kind":"mongrel_kv","model_fingerprint":")" + hex32(iso_env.model_fingerprint) +
               R"(","adapter_fingerprint":null,"layer_set":[0,1],"shape":[4,2,2],"dtype":"f16","quantization":"f16",)" +
               R"("position_contract":"hybrid_state","payload_reference":"q4.mhsp","checksum":")" + hex32(iso_cb) +
               R"(","enable_thinking":false,"captured_token_origin":0})";
      };
      Policy win_pol;
      win_pol.allowed_dirs.push_back(win_dir.path);
      PageSpec win_sp;
      win_sp.path = "q4.mhsp";

      const std::string exp_man = make_win_man("1", "2");
      write_all(win_dir.path / "q4.mhsp.manifest.json", std::vector<uint8_t>(exp_man.begin(), exp_man.end()));
      bool exp_threw = false;
      try { (void)load_and_hydrate(win_pol, mhsp_fp32_st, {win_sp}); } catch (const Error &e) { exp_threw = (e.kind() == ErrorKind::Security); }
      CHECK(exp_threw);

      const std::string fut_man = make_win_man("9999999999", "0");
      write_all(win_dir.path / "q4.mhsp.manifest.json", std::vector<uint8_t>(fut_man.begin(), fut_man.end()));
      bool fut_threw = false;
      try { (void)load_and_hydrate(win_pol, mhsp_fp32_st, {win_sp}); } catch (const Error &e) { fut_threw = (e.kind() == ErrorKind::Security); }
      CHECK(fut_threw);

      const std::string unb_man = make_win_man("1", "0");
      write_all(win_dir.path / "q4.mhsp.manifest.json", std::vector<uint8_t>(unb_man.begin(), unb_man.end()));
      const auto h_unb = std::get<Qwen4MhspHydration>(load_and_hydrate(win_pol, mhsp_fp32_st, {win_sp}));
      CHECK(h_unb.n_pos == h_iso.n_pos);
    }

    // CHSP strict geometry check: mismatched hidden must fail closed even when layer_pattern matches!
    const auto chsp_raw = read_all(conf / "positive/chsp_v2_int8_g32.chsp");
    mk_chsp_page_t chsp_pg{};
    CHECK(mk_chsp_decode(chsp_raw.data(), chsp_raw.size(), &chsp_pg) == MK_OK);
    TargetSpec bad_chsp_tgt = TargetSpec::from_chsp_page(chsp_pg);
    mk_chsp_page_free(&chsp_pg);
    bad_chsp_tgt.hidden += 1u;
    PageSpec chsp_sp;
    chsp_sp.path = "positive/chsp_v2_int8_g32.chsp";
    bool chsp_threw = false;
    try {
      (void)load_and_hydrate(pol, bad_chsp_tgt, {chsp_sp});
    } catch (const Error &e) {
      chsp_threw = (e.kind() == ErrorKind::UnsupportedArchitecture);
    }
    CHECK(chsp_threw);
  }

  // Case-sensitive canonical escape_standard_cache_salt parity!
  CHECK(escape_standard_cache_salt("normal") == "normal");
  CHECK(escape_standard_cache_salt("mongrelkv:deadbeef") == "standard:mongrelkv:deadbeef");
  CHECK(escape_standard_cache_salt("MONGRELKV:DEADBEEF") == "MONGRELKV:DEADBEEF");
}

void test_accel_bit_exact_parity_and_atomic_fast_paths() {
  namespace accel = inferd::mk_accel;

  // 1. Bit-exact SHA-256 parity (HW SHA-NI / ARM64 SHA2 vs scalar vs upstream v1.0.0 mk_sha256)
  {
    const size_t lens[] = {0, 1, 2, 3, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 255, 513, 1024, 4097, 131073};
    std::vector<uint8_t> buf(131073u + 16u);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 173u + 29u) & 0xFFu);
    for (size_t off : {size_t{0}, size_t{1}, size_t{3}, size_t{7}}) {
      for (size_t len : lens) {
        const uint8_t *p = buf.data() + off;
        uint8_t ref[32]{}, hw[32]{}, sc[32]{};
        mk_sha256(p, len, ref);
        accel::sha256(p, len, hw);
        accel::sha256_scalar(p, len, sc);
        CHECK(std::memcmp(ref, hw, 32) == 0);
        CHECK(std::memcmp(ref, sc, 32) == 0);
      }
    }
    // Streaming Sha256Ctx parity with arbitrary chunk splits
    uint8_t full_ref[32]{}, stream_out[32]{};
    mk_sha256(buf.data(), 4097u, full_ref);
    accel::Sha256Ctx st;
    accel::sha256_init(st);
    accel::sha256_update(st, buf.data(), 13u);
    accel::sha256_update(st, buf.data() + 13u, 64u);
    accel::sha256_update(st, buf.data() + 77u, 51u);
    accel::sha256_update(st, buf.data() + 128u, 4097u - 128u);
    accel::sha256_final(st, stream_out);
    CHECK(std::memcmp(full_ref, stream_out, 32) == 0);
  }

  // 2. Bit-exact IEEE 802.3 CRC32 (0xEDB88320) parity (PCLMULQDQ / ARM64 HW vs slicing-by-8 vs v1.0.0 mk_crc32)
  {
    std::vector<uint8_t> buf(65537u + 32u);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<uint8_t>((i * 199u + 71u) & 0xFFu);
    for (size_t off : {size_t{0}, size_t{1}, size_t{3}, size_t{7}, size_t{15}}) {
      for (size_t len = 0; len <= 130u; ++len) {
        const uint8_t *p = buf.data() + off;
        const uint32_t ref = mk_crc32(p, len);
        const uint32_t hw = accel::crc32(p, len);
        const uint32_t s8 = accel::crc32_slicing8_update(0u, p, len);
        CHECK(hw == ref);
        CHECK(s8 == ref);
      }
      for (size_t len : {size_t{255}, size_t{256}, size_t{513}, size_t{1023}, size_t{1024}, size_t{1025}, size_t{4097}, size_t{65537}}) {
        const uint8_t *p = buf.data() + off;
        const uint32_t ref = mk_crc32(p, len);
        CHECK(accel::crc32(p, len) == ref);
        CHECK(accel::crc32_slicing8_update(0u, p, len) == ref);
      }
    }
    // Non-zero init_crc streaming continuity check
    const uint32_t full_crc = mk_crc32(buf.data() + 3u, 4097u);
    const uint32_t c1 = accel::crc32_update(0u, buf.data() + 3u, 1111u);
    const uint32_t c2 = accel::crc32_update(c1, buf.data() + 3u + 1111u, 4097u - 1111u);
    CHECK(c2 == full_crc);
    const uint32_t s1 = accel::crc32_slicing8_update(0u, buf.data() + 3u, 1111u);
    const uint32_t s2 = accel::crc32_slicing8_update(s1, buf.data() + 3u + 1111u, 4097u - 1111u);
    CHECK(s2 == full_crc);
  }

  // 3. HMAC-SHA256, combined_page_checksum, and >=2 MiB parallel_hash_and_crc32 parity
  {
    const std::string keys[] = {"short-k", std::string(64, 'K'), std::string(100, 'L')};
    const std::string msg = "canonical-manifest-signing-bytes-payload-for-hmac-parity";
    for (const auto &k : keys) {
      uint8_t ref[32]{}, got[32]{};
      CHECK(mk_hmac_sha256(reinterpret_cast<const uint8_t *>(k.data()), k.size(),
                           reinterpret_cast<const uint8_t *>(msg.data()), msg.size(), ref) == MK_OK);
      accel::hmac_sha256(reinterpret_cast<const uint8_t *>(k.data()), k.size(),
                         reinterpret_cast<const uint8_t *>(msg.data()), msg.size(), got);
      CHECK(std::memcmp(ref, got, 32) == 0);
    }
    std::vector<uint8_t> big(2u * 1024u * 1024u + 17u);
    for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<uint8_t>((i * 53u + 9u) & 0xFFu);
    uint8_t ref_sha[32]{}, got_sha[32]{};
    mk_sha256(big.data(), big.size(), ref_sha);
    const uint32_t ref_crc = mk_crc32(big.data(), big.size());
    uint32_t got_crc = 0u;
    accel::parallel_hash_and_crc32(big.data(), big.size(), true, got_sha, got_crc);
    CHECK(std::memcmp(ref_sha, got_sha, 32) == 0);
    CHECK(got_crc == ref_crc);

    uint8_t ref_comb[32]{}, got_comb[32]{};
    CHECK(mk_combined_page_checksum(reinterpret_cast<const uint8_t *>(msg.data()), msg.size(),
                                    big.data(), big.size(), ref_comb) == MK_OK);
    accel::combined_page_checksum(reinterpret_cast<const uint8_t *>(msg.data()), msg.size(),
                                  big.data(), big.size(), got_comb);
    CHECK(std::memcmp(ref_comb, got_comb, 32) == 0);
  }

  // 4. Bit-exact IEEE-754 SIMD/scalar conversion parity (FP32->BF16, FP16->BF16, FP16->FP32) + non-finite rejection
  {
    std::vector<float> vals = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.125f, 3.38953139e38f, -3.38953139e38f, 1e-38f, -1e-40f};
    // Include ties-to-even bit patterns across SIMD width + tail (37 elements)
    const uint32_t edge_bits[] = {0x3F808000u, 0x3F818000u, 0x3F807FFFu, 0x3F808001u, 0xBF808000u, 0xBF818000u,
                                  0x00000001u, 0x80000001u, 0x7F7F7FFFu, 0xFF7F7FFFu};
    for (uint32_t b : edge_bits) {
      float f = 0.0f;
      std::memcpy(&f, &b, 4);
      vals.push_back(f);
    }
    while (vals.size() < 37u) vals.push_back(static_cast<float>(vals.size()) * 0.375f - 5.0f);
    std::vector<uint16_t> got_bf(vals.size(), 0u), ref_bf(vals.size(), 0u);
    CHECK(accel::narrow_f32_to_bf16_into(vals.data(), vals.size(), got_bf.data()));
    for (size_t i = 0; i < vals.size(); ++i) {
      CHECK(mk_f32_to_bf16_finite(vals[i], &ref_bf[i]) == MK_OK);
      CHECK(got_bf[i] == ref_bf[i]);
    }
    // Reject NaN, +/-Inf, and RNE-overflow-to-Inf (0x7F7F8000, 0xFF7F8000, 0x7F7FFFFF)
    for (uint32_t bad_b : {0x7FC00000u, 0x7F800000u, 0xFF800000u, 0x7F7F8000u, 0xFF7F8000u, 0x7F7FFFFFu}) {
      auto bad = vals;
      std::memcpy(&bad[19], &bad_b, 4);
      uint16_t dummy = 0u;
      CHECK(mk_f32_to_bf16_finite(bad[19], &dummy) != MK_OK);
      CHECK(!accel::narrow_f32_to_bf16_into(bad.data(), bad.size(), got_bf.data()));
    }

    // Exhaustive all-finite FP16 -> FP32 & BF16 parity against v1.0.0 mk_f16_to_f32 + mk_f32_to_bf16_finite
    std::vector<uint8_t> all_f16;
    std::vector<float> ref_f32;
    std::vector<uint16_t> ref_f16_bf;
    all_f16.reserve(65536u * 2u);
    for (uint32_t h = 0; h < 65536u; ++h) {
      if ((h & 0x7C00u) == 0x7C00u) {
        // Non-finite FP16 must be rejected
        uint8_t two[2] = {static_cast<uint8_t>(h & 0xFFu), static_cast<uint8_t>(h >> 8u)};
        float dummy_f = 0.0f;
        uint16_t dummy_b = 0u;
        CHECK(!accel::f16_bytes_to_f32_into(two, 1u, &dummy_f));
        CHECK(!accel::f16_bytes_to_bf16_into(two, 1u, &dummy_b));
        continue;
      }
      all_f16.push_back(static_cast<uint8_t>(h & 0xFFu));
      all_f16.push_back(static_cast<uint8_t>(h >> 8u));
      float f = mk_f16_to_f32(static_cast<uint16_t>(h));
      ref_f32.push_back(f);
      uint16_t b = 0u;
      CHECK(mk_f32_to_bf16_finite(f, &b) == MK_OK);
      ref_f16_bf.push_back(b);
    }
    std::vector<float> got_f32(ref_f32.size(), 0.0f);
    std::vector<uint16_t> got_f16_bf(ref_f16_bf.size(), 0u);
    CHECK(accel::f16_bytes_to_f32_into(all_f16.data(), ref_f32.size(), got_f32.data()));
    CHECK(accel::f16_bytes_to_bf16_into(all_f16.data(), ref_f16_bf.size(), got_f16_bf.data()));
    for (size_t i = 0; i < ref_f32.size(); ++i) {
      uint32_t rb = 0u, gb = 0u;
      std::memcpy(&rb, &ref_f32[i], 4);
      std::memcpy(&gb, &got_f32[i], 4);
      CHECK(rb == gb);
      CHECK(got_f16_bf[i] == ref_f16_bf[i]);
    }
  }

  // 5. Direct hybrid KV (F16 & Q8_0) range decode parity + blocked GDN transpose parity
  {
    const size_t n_el = 3u * 2u * 64u; // 3 tokens, 2 heads, 64 dim
    std::vector<float> src(n_el);
    for (size_t i = 0; i < n_el; ++i) src[i] = static_cast<float>(static_cast<int>(i % 41) - 20) * 0.125f;
    for (uint8_t kvt : {static_cast<uint8_t>(MK_HYBRID_KV_F16), static_cast<uint8_t>(MK_HYBRID_KV_Q8_0)}) {
      std::vector<uint8_t> enc;
      if (kvt == MK_HYBRID_KV_F16) {
        enc.resize(n_el * 2u);
        for (size_t i = 0; i < n_el; ++i) {
          uint16_t h = 0u;
          CHECK(mk_f32_to_f16_finite(src[i], &h) == MK_OK);
          enc[i * 2u] = static_cast<uint8_t>(h & 0xFFu);
          enc[i * 2u + 1u] = static_cast<uint8_t>(h >> 8u);
        }
      } else {
        uint8_t *qptr = nullptr;
        size_t qlen = 0u;
        CHECK(mk_hybrid_kv_quantize_q8_0(src.data(), n_el, &qptr, &qlen) == MK_OK);
        enc.assign(qptr, qptr + qlen);
        mk_free(qptr);
      }
      std::vector<float> ref_f(n_el);
      CHECK(mk_hybrid_kv_dequantize(enc.data(), enc.size(), kvt, 3u, 2u, 64u, ref_f.data(), n_el) == MK_OK);
      // Test misaligned slice [13 .. 13 + 179)
      const size_t start = 13u, count = 179u;
      std::vector<uint16_t> got_b(count, 0u);
      CHECK(accel::hybrid_kv_dequant_range_to_bf16(enc.data(), enc.size(), kvt, n_el, start, count, got_b.data()) ==
            accel::kWireOk);
      for (size_t i = 0; i < count; ++i) {
        uint16_t rb = 0u;
        CHECK(mk_f32_to_bf16_finite(ref_f[start + i], &rb) == MK_OK);
        CHECK(got_b[i] == rb);
      }
    }

    // Blocked 16x16 GDN transpose parity on non-16-multiple (3x19x23) and 16-multiple (4x32x32)
    for (auto [nv, dv, dk] : std::vector<std::tuple<size_t, size_t, size_t>>{{3, 19, 23}, {4, 32, 32}}) {
      std::vector<float> in(nv * dv * dk), out(nv * dk * dv, -1.0f);
      for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<float>(i) * 0.25f;
      accel::transpose_gdn_nv_dv_dk_to_nv_dk_dv(in.data(), out.data(), nv, dv, dk);
      for (size_t h = 0; h < nv; ++h)
        for (size_t k = 0; k < dk; ++k)
          for (size_t v = 0; v < dv; ++v)
            CHECK(out[(h * dk + k) * dv + v] == in[(h * dv + v) * dk + k]);
    }
  }

  // 6. Exception-safe JoinAll parallel_for / parallel_for_throwing + coalesce_contiguous_page_runs
  {
    std::string perr;
    const bool ok = accel::parallel_for(
        64u,
        4u,
        [&](size_t i, std::string &e) -> bool {
          if (i == 17u) {
            e = "boom-17";
            return false;
          }
          return true;
        },
        perr);
    CHECK(!ok && perr == "boom-17");

    bool caught = false;
    try {
      accel::parallel_for_throwing(64u, 4u, [](size_t i) {
        if (i == 23u) throw std::runtime_error("thrown-23");
      });
    } catch (const std::runtime_error &ex) {
      caught = (std::string(ex.what()) == "thrown-23");
    }
    CHECK(caught);

    const std::vector<int> pages = {5, 6, 7, 2, 10, 11};
    std::vector<std::tuple<size_t, int, size_t>> runs;
    CHECK(accel::coalesce_contiguous_page_runs(pages, pages.size(), [&](size_t l0, int p0, size_t cnt) {
      runs.emplace_back(l0, p0, cnt);
      return true;
    }));
    CHECK(runs.size() == 3u);
    CHECK(runs[0] == std::make_tuple(size_t{0}, 5, size_t{3}));
    CHECK(runs[1] == std::make_tuple(size_t{3}, 2, size_t{1}));
    CHECK(runs[2] == std::make_tuple(size_t{4}, 10, size_t{2}));
  }

  // 7. Bit-exact parity between direct zero-FP32 load_and_hydrate_into_cache_view and reference FP32 path
  //    (BF16 + KV8, multi-block, mixed BF16/INT8/INT4 layers) + atomic no-mutation on corrupt wire payload!
  {
    const auto tmp = std::filesystem::temp_directory_path() / ("inferd_mk_parity_" + std::to_string(::getpid()));
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);
    const uint32_t n_tok = 40u; // spans 3 KV blocks when KV_BLOCK=16!
    std::vector<std::vector<float>> f_k(24), f_v(24);
    std::vector<mk_mkkv_layer_input_t> finp(24);
    for (int l = 0; l < 24; ++l) {
      const bool glob = mk_mkkv_is_global_layer(static_cast<uint16_t>(l)) != 0;
      const uint16_t hd = glob ? 512u : 256u;
      const size_t ne = size_t{n_tok} * 2u * hd;
      f_k[l].resize(ne);
      f_v[l].resize(ne);
      for (size_t i = 0; i < ne; ++i) {
        f_k[l][i] = static_cast<float>(static_cast<int>((i + static_cast<size_t>(l) * 11u) % 37) - 18) * 0.125f;
        f_v[l][i] = static_cast<float>(static_cast<int>((i + static_cast<size_t>(l) * 7u) % 29) - 14) * 0.125f;
      }
      mk_mkkv_quant_t q = (l == 23) ? MK_MKKV_QUANT_INT8_G32 : (glob ? MK_MKKV_QUANT_BF16 : MK_MKKV_QUANT_INT4_G32);
      finp[l] = mk_mkkv_layer_input_t{static_cast<uint16_t>(l), hd, static_cast<uint8_t>(glob ? 1 : 0), q,
                                      f_k[l].data(), f_v[l].data()};
    }
    uint8_t *enc = nullptr;
    size_t enc_len = 0;
    CHECK(mk_mkkv_encode_v2(MK_SCOPE_FULL_0_23, n_tok, 2u, finp.data(), 24u, 1, &enc, &enc_len) == MK_OK);
    {
      std::ofstream ofs(tmp / "full24.mkkv", std::ios::binary);
      ofs.write(reinterpret_cast<const char *>(enc), static_cast<std::streamsize>(enc_len));
    }
    // Create corrupted copy with NaN BF16 in global layer 17 (last BF16 layer) to test atomic no-mutation!
    std::vector<uint8_t> corrupt(enc, enc + enc_len);
    mk_mkkv_page_t parsed{};
    CHECK(mk_mkkv_parse(enc, enc_len, 1, &parsed) == MK_OK);
    const size_t k17_off = static_cast<size_t>(parsed.layers[17].k_data - enc);
    corrupt[k17_off] = 0xC0u;
    corrupt[k17_off + 1u] = 0x7Fu; // BF16 NaN
    mk_mkkv_page_free(&parsed);
    {
      std::ofstream ofs(tmp / "corrupt.mkkv", std::ios::binary);
      ofs.write(reinterpret_cast<const char *>(corrupt.data()), static_cast<std::streamsize>(corrupt.size()));
    }
    const std::string ok_sha = sha256_hex(enc, enc_len);
    const std::string bad_sha = sha256_hex(corrupt.data(), corrupt.size());
    mk_free(enc);

    struct ParityModel final : StubModel {
      int num_blocks = 0;
      std::vector<std::vector<char>> data_bufs, scale_bufs;
      ParityModel(core::CacheLayout lay, int blocks)
          : StubModel(1, blocks, 2, 2048, [](int, int, std::string &) { return 1; }), num_blocks(blocks) {
        L = std::move(lay);
        data_bufs.resize(L.specs.size());
        scale_bufs.resize(L.specs.size());
        const size_t ns = static_cast<size_t>(blocks) * KV_BLOCK;
        for (size_t i = 0; i < L.specs.size(); ++i) {
          const auto &c = L.specs[i];
          data_bufs[i].assign(static_cast<size_t>(c.planes) * ns * c.row_bytes(), 0x5A);
          if (c.scales) scale_bufs[i].assign(static_cast<size_t>(c.planes) * ns * 4u, 0x5A);
        }
      }
      void block_regions(int b, const core::RegionFn &f) override {
        const size_t ns = static_cast<size_t>(num_blocks) * KV_BLOCK;
        L.walk_block(b, ns, [&](int s, bool sc, size_t off, size_t n) {
          f((sc ? scale_bufs[s] : data_bufs[s]).data() + off, n);
        });
      }
      void slot_regions(int s, const core::RegionFn &f) override {
        L.walk_slot(s, [&](int i, size_t off, size_t n) { f(data_bufs[i].data() + off, n); });
      }
    };

    auto make_layout = [](core::Precision p) {
      core::CacheLayout lay;
      for (int l = 0; l < 24; ++l) {
        const bool glob = mk_mkkv_is_global_layer(static_cast<uint16_t>(l)) != 0;
        for (int side = 0; side < 2; ++side) {
          core::CacheSpec c;
          c.kind = glob ? core::CacheKind::PagedKV : core::CacheKind::PagedWindow;
          c.layer = l;
          c.name = "L" + std::to_string(l) + (side ? ".v" : ".k");
          c.pool = l;
          c.side = side;
          c.planes = 2;
          c.row_elems = glob ? 512 : 256;
          c.prec = p;
          c.scales = (p == core::Precision::I8);
          lay.specs.push_back(c);
        }
      }
      return lay;
    };

    Policy pol;
    pol.allowed_dirs.push_back(tmp);
    const int nblk = static_cast<int>((n_tok + KV_BLOCK - 1) / KV_BLOCK);
    std::vector<int> blocks(nblk);
    for (int i = 0; i < nblk; ++i) blocks[i] = nblk - 1 - i; // reversed physical order!

    PageSpec sp;
    sp.path = "full24.mkkv";
    sp.expected_sha256 = ok_sha;
    const auto iso_ok = compute_isolation_token(std::nullopt, {ok_sha}, std::nullopt, std::nullopt, 0u);

    for (core::Precision prec : {core::Precision::BF16, core::Precision::I8}) {
      const auto tgt = TargetSpec::bolt_e4b(prec);
      ParityModel m_ref(make_layout(prec), nblk);
      ParityModel m_fast(make_layout(prec), nblk);

      // Reference path: load_and_hydrate -> FP32 HydratedPrefix -> hydrate_into_cache_view
      const HydratedPrefix hp = load_and_hydrate(pol, tgt, {sp}, std::nullopt);
      hydrate_into_cache_view(m_ref, blocks, 0, tgt, hp);

      // Fast path: zero-FP32 direct wire -> CacheView
      int fast_end = 0;
      std::vector<int> fast_toks;
      load_and_hydrate_into_cache_view(pol, tgt, {sp}, std::nullopt, iso_ok.isolation_key, m_fast, blocks, 0,
                                       nullptr, 4, fast_end, fast_toks);
      CHECK(fast_end == static_cast<int>(n_tok));
      CHECK(m_ref.data_bufs == m_fast.data_bufs);
      CHECK(m_ref.scale_bufs == m_fast.scale_bufs);

      // Corrupt wire page must fail closed atomically WITHOUT mutating a single byte of CacheView!
      ParityModel m_bad(make_layout(prec), nblk);
      const auto before_data = m_bad.data_bufs;
      const auto before_scales = m_bad.scale_bufs;
      PageSpec sp_bad;
      sp_bad.path = "corrupt.mkkv";
      sp_bad.expected_sha256 = bad_sha;
      const auto iso_bad = compute_isolation_token(std::nullopt, {bad_sha}, std::nullopt, std::nullopt, 0u);
      bool threw = false;
      try {
        load_and_hydrate_into_cache_view(pol, tgt, {sp_bad}, std::nullopt, iso_bad.isolation_key, m_bad, blocks, 0,
                                         nullptr, 4, fast_end, fast_toks);
      } catch (const Error &) {
        threw = true;
      }
      CHECK(threw);
      CHECK(m_bad.data_bufs == before_data);
      CHECK(m_bad.scale_bufs == before_scales);
    }

    std::filesystem::remove_all(tmp);
  }
}

void test_wave2_f2_metal_scrub_and_scope8_coverage() {
  // 1. F2: Metal Scheduler error paths must synchronously scrub dirty slot & block regions before returning them.
  {
    SpillStubModel model(/*slots=*/2, /*blocks=*/8);
    StubBackend be;
    Scheduler sched(model, be, /*max_running=*/2, /*step_tokens=*/256);

    std::vector<Event> events;
    sched.emit = [&](Event e) { events.push_back(std::move(e)); };

    // Case A: Hydrator writes dirty 0xAB bytes into slot and block, then returns an error.
    sched.mongrel_kv_hydrate = [](Scheduler::Seq &seq, Model &m, int &end_pos, std::vector<int> &toks) -> std::string {
      m.slot_regions(seq.slot, [](char *p, size_t n) { if (p && n) std::memset(p, 0xAB, n); });
      for (int b : seq.blocks) {
        m.block_regions(b, [](char *p, size_t n) { if (p && n) std::memset(p, 0xCD, n); });
      }
      end_pos = 16;
      toks.assign(16, 1);
      return "error: simulated_mid_hydration_failure";
    };

    Request r1;
    r1.id = 7001;
    r1.prompt = {42, 43};
    r1.max_tokens = 4;
    r1.no_cache = true;
    r1.mongrel_kv = true;
    r1.mongrel_kv_prefix_tokens = 16;
    r1.mongrel_kv_salt = "mongrelkv:" + std::string(64, 'a');
    MongrelKvPageSpec ps;
    ps.path = "dummy.mkkv";
    r1.mongrel_kv_pages.push_back(ps);
    CHECK(sched.invalid(r1).empty());
    sched.submit(r1);
    sched.step();
    CHECK(!events.empty() && events.back().done && events.back().reason.find("simulated_mid_hydration_failure") != std::string::npos);

    // Every byte of slot and allocated blocks MUST be scrubbed to 0!
    bool any_dirty = false;
    for (char c : model.slot_mem) { if (c == static_cast<char>(0xAB)) any_dirty = true; }
    for (char c : model.blk_mem) { if (c == static_cast<char>(0xCD)) any_dirty = true; }
    CHECK(!any_dirty);

    // Case B: Hydrator returns "" (success) with dirty bytes, but actual_end_pos != mongrel_kv_prefix_tokens!
    events.clear();
    sched.mongrel_kv_hydrate = [](Scheduler::Seq &seq, Model &m, int &end_pos, std::vector<int> &toks) -> std::string {
      m.slot_regions(seq.slot, [](char *p, size_t n) { if (p && n) std::memset(p, 0xEF, n); });
      for (int b : seq.blocks) {
        m.block_regions(b, [](char *p, size_t n) { if (p && n) std::memset(p, 0xFE, n); });
      }
      end_pos = 12; // disagrees with r1.mongrel_kv_prefix_tokens == 16!
      toks.assign(12, 1);
      return "";
    };
    r1.id = 7002;
    CHECK(sched.invalid(r1).empty());
    sched.submit(r1);
    sched.step();
    CHECK(!events.empty() && events.back().done && events.back().reason.find("disagrees with request metadata") != std::string::npos);
    for (char c : model.slot_mem) { CHECK(c != static_cast<char>(0xEF)); }
    for (char c : model.blk_mem) { CHECK(c != static_cast<char>(0xFE)); }
  }

  // 2. scope_id=8 ('generic_global') + Gemma 4 30L/60L/E2B (num_kv_shared_layers) complete global coverage.
  {
    TempDir tmp;
    const std::string cfg_e2b = R"({
      "model_type": "gemma4",
      "num_hidden_layers": 35,
      "num_kv_shared_layers": 20,
      "num_key_value_heads": 4,
      "num_global_key_value_heads": 1,
      "head_dim": 256,
      "global_head_dim": 512,
      "layer_types": [
        "sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
        "sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
        "sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
        "sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
        "sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
        "sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention",
        "sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"
      ]
    })";
    const auto tgt_e2b = TargetSpec::from_config_json(json::parse(cfg_e2b), false, false, false);
    CHECK(tgt_e2b.kind == TargetKind::HybridSparseAttention);
    CHECK(tgt_e2b.num_layers == 15u);
    CHECK(tgt_e2b.num_kv_heads == 1u);

    const uint32_t n_tok = 4u;
    const size_t ne = size_t{n_tok} * 1u * 512u;
    std::vector<float> k(ne, 0.25f), v(ne, -0.25f);
    std::vector<mk_mkkv_layer_input_t> inps = {
        {4u, 512u, 1u, MK_MKKV_QUANT_BF16, k.data(), v.data()},
        {9u, 512u, 1u, MK_MKKV_QUANT_BF16, k.data(), v.data()},
        {14u, 512u, 1u, MK_MKKV_QUANT_INT8_G32, k.data(), v.data()},
    };
    uint8_t *enc = nullptr;
    size_t enc_len = 0u;
    CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tok, 1u, inps.data(), 3u, 0, &enc, &enc_len) == MK_OK);
    write_all(tmp.path / "e2b_s8.mkkv", std::vector<uint8_t>(enc, enc + enc_len));
    mk_free(enc);

    // Partial (missing layer 14) must fail closed!
    uint8_t *enc_bad = nullptr;
    size_t enc_bad_len = 0u;
    CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tok, 1u, inps.data(), 2u, 0, &enc_bad, &enc_bad_len) == MK_OK);
    write_all(tmp.path / "e2b_partial.mkkv", std::vector<uint8_t>(enc_bad, enc_bad + enc_bad_len));
    mk_free(enc_bad);

    Policy pol;
    pol.allowed_dirs.push_back(tmp.path);
    PageSpec sp;
    sp.path = "e2b_s8.mkkv";
    const auto hp = load_and_hydrate(pol, tgt_e2b, {sp}, std::nullopt);
    CHECK(std::holds_alternative<SparseMkkvHydration>(hp));
    const auto &mkkv_e2b = std::get<SparseMkkvHydration>(hp);
    CHECK(mkkv_e2b.scope == MK_SCOPE_GENERIC_GLOBAL);
    CHECK(mkkv_e2b.layers.size() == 3u);

    PageSpec sp_bad;
    sp_bad.path = "e2b_partial.mkkv";
    CHECK_THROWS_KIND(load_and_hydrate(pol, tgt_e2b, {sp_bad}, std::nullopt), ErrorKind::UnsupportedArchitecture);
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    const auto conf = conformance_dir(argc, argv);
    CHECK(std::filesystem::is_directory(conf));
    const auto vbytes = read_all(conf / "vectors.json");
    const json::Value vectors = json::parse(std::string(reinterpret_cast<const char *>(vbytes.data()), vbytes.size()));

    test_positive_conformance_all_11(conf, vectors);
    test_negative_rope_and_security(conf, vectors);
    test_arch_runtime_kv8_and_live_scheduler_spill_isolation(conf);
    test_accel_bit_exact_parity_and_atomic_fast_paths();
    test_wave2_f2_metal_scrub_and_scope8_coverage();
    std::cout << "inferd mongrelkv C++ host conformance, KV8 & Scheduler/SpillTier isolation tests: ALL PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}

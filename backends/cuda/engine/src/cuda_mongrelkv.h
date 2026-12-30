// Opt-in MongrelKV v1/v2 live GPU hydration for inferd's CUDA engine (FN Qwen4/Flash-Next & GL Muse Glimmer).
// Consumes canonical <mongrelkv.h> directly — zero duplicated wire codec, manifest parser, or salt derivation.
#pragma once

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct CudaMongrelKvPageSpec {
  std::string path;
  std::string manifest_path;
  std::string raw_path;
  bool has_pos_offset = false;
  uint32_t pos_offset = 0;
  bool has_expected_crc32 = false;
  uint32_t expected_crc32 = 0;
  std::string expected_sha256;
  std::string expected_system_prompt_sha256;
  std::string expected_base_fingerprint;
  std::string expected_model_fingerprint;
  std::string expected_tokenizer_fingerprint;
  std::string expected_adapter_fingerprint;
  std::string expected_prefix_token_sha256;
  std::string tenant_id;
};

// Clamp max_tokens to remaining context room after accounting for eff_prompt (including any
// hydrated MongrelKV prefix tokens) and the speculative/decode guard margin (block + 1).
// Returns false only when even 1 generated token cannot fit.
inline bool cuda_mk_clamp_context_budget(int64_t eff_prompt, int block, int max_ctx, int &max_tokens) noexcept {
  const int64_t avail = static_cast<int64_t>(max_ctx) - eff_prompt - static_cast<int64_t>(block) - 1;
  if (avail < 1) return false;
  if (static_cast<int64_t>(max_tokens) > avail) {
    max_tokens = static_cast<int>(avail);
  }
  return true;
}

#if defined(__has_include) && __has_include(<mongrelkv.h>)
#define INFERD_CUDA_HAS_MONGRELKV 1
#include <mongrelkv.h>

namespace inferd::cuda_mk {

constexpr size_t kMaxManifestBytes = MK_MAX_MANIFEST_BYTES;
constexpr size_t kMaxHmacKeyFileBytes = 4096u;

struct Policy {
  std::vector<std::filesystem::path> allowed_dirs;
  std::optional<std::string> expected_base_fingerprint;
  std::optional<bool> expected_is_oscar_rv_folded;
  std::optional<std::string> expected_system_prompt_sha256;
  std::vector<uint8_t> hmac_key;
  bool require_manifest = false;
  bool require_checksum = false;
  bool require_system_prompt_sha256 = false;
  bool require_base_fingerprint = false;
  bool strict_bolt_geometry = false;

  bool enabled() const noexcept { return !allowed_dirs.empty(); }
  bool manifest_required() const noexcept {
    return require_manifest || require_checksum || require_system_prompt_sha256 ||
           require_base_fingerprint || !hmac_key.empty() ||
           expected_system_prompt_sha256.has_value() ||
           expected_base_fingerprint.has_value() ||
           expected_is_oscar_rv_folded.has_value();
  }
  ~Policy() {
    if (!hmac_key.empty()) {
      volatile uint8_t *p = hmac_key.data();
      for (size_t i = 0; i < hmac_key.size(); ++i) p[i] = 0u;
    }
  }
};

inline bool flag_on(const char *name) {
  const char *v = std::getenv(name);
  if (!v || !*v) return false;
  return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
}

inline bool valid_env_name(std::string_view s) {
  if (s.empty()) return false;
  auto lead = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; };
  auto cont = [&](unsigned char c) { return lead(c) || (c >= '0' && c <= '9'); };
  if (!lead(static_cast<unsigned char>(s[0]))) return false;
  for (size_t i = 1; i < s.size(); ++i) if (!cont(static_cast<unsigned char>(s[i]))) return false;
  return true;
}

inline bool read_hmac_key_file(const std::string &path, std::vector<uint8_t> &out, std::string &err) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    err = "refusing symlink or unreadable INFERD_MONGREL_KV_HMAC_KEY_FILE";
    return false;
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (st.st_mode & 077) != 0 ||
      st.st_size <= 0 || static_cast<size_t>(st.st_size) > kMaxHmacKeyFileBytes) {
    ::close(fd);
    err = "INFERD_MONGREL_KV_HMAC_KEY_FILE must be a non-empty regular 0600 file <= 4096 bytes";
    return false;
  }
  out.clear();
  uint8_t buf[512];
  for (;;) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n < 0) { if (errno == EINTR) continue; ::close(fd); err = "read HMAC key file failed"; return false; }
    if (n == 0) break;
    if (out.size() + static_cast<size_t>(n) > kMaxHmacKeyFileBytes) { ::close(fd); err = "HMAC key file too large"; return false; }
    out.insert(out.end(), buf, buf + n);
  }
  ::close(fd);
  while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
  if (out.empty()) { err = "INFERD_MONGREL_KV_HMAC_KEY_FILE is empty"; return false; }
  return true;
}

inline Policy &global_policy() {
  static Policy p;
  return p;
}

inline bool init_policy_from_env(const std::string &model_dir, Policy &p, std::string &err) {
  p = Policy{};
  if (const char *dirs = std::getenv("INFERD_MONGREL_KV_DIR"); dirs && *dirs) {
    std::string s(dirs);
    size_t pos = 0;
    while (pos <= s.size()) {
      size_t col = s.find(':', pos);
      std::string item = col == std::string::npos ? s.substr(pos) : s.substr(pos, col - pos);
      if (!item.empty()) p.allowed_dirs.emplace_back(item);
      if (col == std::string::npos) break;
      pos = col + 1u;
    }
  }
  uint8_t tmp32[MK_SHA256_BYTES];
  if (const char *fp = std::getenv("INFERD_MONGREL_KV_EXPECTED_BASE_FP"); fp && *fp) {
    if (mk_hex_decode_32(fp, tmp32) != MK_OK) { err = "INFERD_MONGREL_KV_EXPECTED_BASE_FP invalid 64-hex"; return false; }
    p.expected_base_fingerprint = fp;
  }
  if (const char *sys = std::getenv("INFERD_MONGREL_KV_EXPECTED_SYS_SHA"); sys && *sys) {
    if (mk_hex_decode_32(sys, tmp32) != MK_OK) { err = "INFERD_MONGREL_KV_EXPECTED_SYS_SHA invalid 64-hex"; return false; }
    p.expected_system_prompt_sha256 = sys;
  }
  const char *henv = std::getenv("INFERD_MONGREL_KV_HMAC_KEY_ENV");
  const char *hfile = std::getenv("INFERD_MONGREL_KV_HMAC_KEY_FILE");
  const bool has_henv = henv && *henv;
  const bool has_hfile = hfile && *hfile;
  if (has_henv && has_hfile) { err = "HMAC_KEY_ENV and HMAC_KEY_FILE are mutually exclusive"; return false; }
  p.require_manifest = flag_on("INFERD_MONGREL_KV_REQUIRE_MANIFEST");
  p.require_checksum = flag_on("INFERD_MONGREL_KV_REQUIRE_CHECKSUM");
  p.require_system_prompt_sha256 = flag_on("INFERD_MONGREL_KV_REQUIRE_SYS_SHA");
  p.require_base_fingerprint = flag_on("INFERD_MONGREL_KV_REQUIRE_BASE_FP");
  p.strict_bolt_geometry = flag_on("INFERD_MONGREL_KV_STRICT_BOLT");
  if (!p.enabled() && (p.manifest_required() || p.strict_bolt_geometry || has_henv || has_hfile)) {
    err = "INFERD_MONGREL_KV_* policy env vars require INFERD_MONGREL_KV_DIR";
    return false;
  }
  if (has_henv) {
    if (!valid_env_name(henv)) { err = "INFERD_MONGREL_KV_HMAC_KEY_ENV invalid env name"; return false; }
    const char *sec = std::getenv(henv);
    if (!sec || !*sec) { err = "INFERD_MONGREL_KV_HMAC_KEY_ENV variable unset or empty"; return false; }
    p.hmac_key.assign(reinterpret_cast<const uint8_t *>(sec), reinterpret_cast<const uint8_t *>(sec) + std::strlen(sec));
  } else if (has_hfile) {
    if (!read_hmac_key_file(hfile, p.hmac_key, err)) return false;
  }
  if (p.enabled() && !model_dir.empty()) {
    std::error_code ec;
    auto canon = std::filesystem::canonical(model_dir, ec);
    if (!ec && std::filesystem::is_directory(canon, ec)) {
      uint8_t *raw = nullptr;
      size_t len = 0u;
      const mk_status_t st = mk_read_file_confined(canon.string().c_str(), "mindfall_base_fingerprint.json",
                                                   kMaxManifestBytes, &raw, &len);
      if (st == MK_OK) {
        mk_base_fingerprint_t fp{};
        const mk_status_t pst = mk_base_fingerprint_parse(raw, len, 1, &fp);
        mk_free(raw);
        if (pst != MK_OK || !fp.has_vo_basis_sha256 || !fp.vo_basis_sha256.ptr) {
          mk_base_fingerprint_free(&fp);
          err = "invalid mindfall_base_fingerprint.json";
          return false;
        }
        std::string vo(fp.vo_basis_sha256.ptr, fp.vo_basis_sha256.len);
        if (p.expected_base_fingerprint && !mk_ct_eq_hex32(p.expected_base_fingerprint->c_str(), vo.c_str())) {
          mk_base_fingerprint_free(&fp);
          err = "expected_base_fingerprint disagrees with model mindfall_base_fingerprint.json";
          return false;
        }
        p.expected_base_fingerprint = vo;
        if (fp.has_is_oscar_rv_folded) p.expected_is_oscar_rv_folded = (fp.is_oscar_rv_folded != 0u);
        mk_base_fingerprint_free(&fp);
      } else {
        mk_free(raw);
        if (st != MK_ERR_IO) { err = std::string("failed to load mindfall_base_fingerprint.json: ") + mk_status_str(st); return false; }
      }
    }
  }
  return true;
}

inline bool read_confined_multi(const std::vector<std::filesystem::path> &dirs, const std::string &rel,
                                size_t max_bytes, bool opt_missing, std::vector<uint8_t> &out,
                                std::filesystem::path &found_root, bool &found, std::string &err) {
  found = false;
  if (rel.empty() || rel.find('\0') != std::string::npos) { err = "invalid MongrelKV relative path"; return false; }
  mk_status_t last_st = MK_ERR_IO;
  for (const auto &d : dirs) {
    std::error_code ec;
    auto canon = std::filesystem::canonical(d, ec);
    if (ec || !std::filesystem::is_directory(canon, ec)) continue;
    uint8_t *raw = nullptr;
    size_t len = 0u;
    const mk_status_t st = mk_read_file_confined(canon.string().c_str(), rel.c_str(), max_bytes, &raw, &len);
    if (st == MK_OK) {
      out.assign(raw, raw + len);
      mk_free(raw);
      found_root = canon;
      found = true;
      return true;
    }
    mk_free(raw);
    if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT) {
      err = std::string("confined MongrelKV read rejected: ") + mk_status_str(st);
      return false;
    }
    last_st = st;
  }
  if (opt_missing && last_st == MK_ERR_IO) return true;
  err = "MongrelKV file not accessible inside INFERD_MONGREL_KV_DIR: " + rel;
  return false;
}

struct VerifiedBundle {
  std::vector<uint8_t> blob;
  std::string sha256;
  bool has_manifest = false;
  mk_manifest_t manifest{};
  ~VerifiedBundle() { if (has_manifest) mk_manifest_free(&manifest); }
  VerifiedBundle() = default;
  VerifiedBundle(const VerifiedBundle &) = delete;
  VerifiedBundle &operator=(const VerifiedBundle &) = delete;
  VerifiedBundle(VerifiedBundle &&o) noexcept : blob(std::move(o.blob)), sha256(std::move(o.sha256)),
      has_manifest(o.has_manifest), manifest(o.manifest) { o.has_manifest = false; o.manifest = {}; }
};

inline bool load_and_verify_bundle(const Policy &pol, const CudaMongrelKvPageSpec &sp, bool is_hybrid,
                                   const std::string &req_sys_sha, VerifiedBundle &out, std::string &err) {
  std::filesystem::path root;
  bool ok = false;
  if (!read_confined_multi(pol.allowed_dirs, sp.path, MK_MAX_PAGE_BYTES, false, out.blob, root, ok, err)) return false;
  uint8_t dig[MK_SHA256_BYTES];
  mk_sha256(out.blob.data(), out.blob.size(), dig);
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(dig, MK_SHA256_BYTES, hex);
  out.sha256.assign(hex, MK_SHA256_HEX_LEN);

  std::vector<uint8_t> mbytes, rbytes;
  bool has_m = false, has_r = false;
  std::filesystem::path dummy_root;
  const std::vector<std::filesystem::path> single{root};
  if (!sp.manifest_path.empty()) {
    if (!read_confined_multi(pol.allowed_dirs, sp.manifest_path, kMaxManifestBytes, false, mbytes, dummy_root, has_m, err)) return false;
  } else {
    std::filesystem::path alt(sp.path);
    alt.replace_extension(".manifest.json");
    for (const std::string &cand : {sp.path + ".manifest.json", alt.string()}) {
      if (!read_confined_multi(single, cand, kMaxManifestBytes, true, mbytes, dummy_root, has_m, err)) return false;
      if (has_m) break;
    }
  }
  if (!sp.raw_path.empty()) {
    if (!read_confined_multi(pol.allowed_dirs, sp.raw_path, MK_MAX_PAGE_BYTES, false, rbytes, dummy_root, has_r, err)) return false;
  } else if (has_m) {
    std::filesystem::path alt(sp.path);
    alt.replace_extension(".raw");
    for (const std::string &cand : {sp.path + ".raw", alt.string()}) {
      if (!read_confined_multi(single, cand, MK_MAX_PAGE_BYTES, true, rbytes, dummy_root, has_r, err)) return false;
      if (has_r) break;
    }
  }

  if (!sp.expected_system_prompt_sha256.empty()) {
    uint8_t tmp[MK_SHA256_BYTES];
    if (mk_hex_decode_32(sp.expected_system_prompt_sha256.c_str(), tmp) != MK_OK) {
      err = "mongrel_kv_security_error: invalid request expected_system_prompt_sha256";
      return false;
    }
    if (!req_sys_sha.empty() && !mk_ct_eq_hex32(sp.expected_system_prompt_sha256.c_str(), req_sys_sha.c_str())) {
      err = "mongrel_kv_security_error: request expected_system_prompt_sha256 disagrees with system prompt";
      return false;
    }
  }
  if (!sp.expected_base_fingerprint.empty()) {
    uint8_t tmp[MK_SHA256_BYTES];
    if (mk_hex_decode_32(sp.expected_base_fingerprint.c_str(), tmp) != MK_OK) {
      err = "mongrel_kv_security_error: invalid request expected_base_fingerprint";
      return false;
    }
    if (pol.expected_base_fingerprint &&
        !mk_ct_eq_hex32(sp.expected_base_fingerprint.c_str(), pol.expected_base_fingerprint->c_str())) {
      err = "mongrel_kv_security_error: request expected_base_fingerprint disagrees with server policy";
      return false;
    }
  }

  mk_bundle_policy_t bp{};
  if (sp.has_expected_crc32) { bp.check_crc32 = 1; bp.expected_crc32 = sp.expected_crc32; }
  if (!sp.expected_sha256.empty()) bp.expected_page_sha256 = sp.expected_sha256.c_str();
  if (!pol.hmac_key.empty()) { bp.hmac_key = pol.hmac_key.data(); bp.hmac_key_len = pol.hmac_key.size(); }
  const bool need_m = pol.manifest_required() || !sp.expected_system_prompt_sha256.empty() || !sp.expected_base_fingerprint.empty();
  bp.require_manifest = need_m ? 1 : 0;
  bp.require_checksum = pol.require_checksum ? 1 : 0;
  bp.require_system_prompt_sha256 = pol.require_system_prompt_sha256 ? 1 : 0;
  if (pol.expected_system_prompt_sha256) bp.expected_system_prompt_sha256 = pol.expected_system_prompt_sha256->c_str();
  else if (!sp.expected_system_prompt_sha256.empty()) bp.expected_system_prompt_sha256 = sp.expected_system_prompt_sha256.c_str();
  bp.require_base_fingerprint = pol.require_base_fingerprint ? 1 : 0;
  if (pol.expected_base_fingerprint) bp.expected_vo_basis_sha256 = pol.expected_base_fingerprint->c_str();
  else if (!sp.expected_base_fingerprint.empty()) bp.expected_vo_basis_sha256 = sp.expected_base_fingerprint.c_str();
  if (pol.expected_is_oscar_rv_folded) {
    bp.check_is_oscar_rv_folded = 1;
    bp.expected_is_oscar_rv_folded = *pol.expected_is_oscar_rv_folded ? 1 : 0;
  }
  if (has_m) {
    bp.check_valid_ts = 1;
    bp.current_unix_ts = static_cast<int64_t>(std::time(nullptr));
  }
  bp.is_hybrid_page = is_hybrid ? 1 : 0;

  const mk_status_t st = mk_verify_manifest_bundle(
      out.blob.data(), out.blob.size(),
      has_m ? mbytes.data() : nullptr, has_m ? mbytes.size() : 0u,
      has_r ? rbytes.data() : nullptr, has_r ? rbytes.size() : 0u,
      has_r ? 1 : 0, &bp, has_m ? &out.manifest : nullptr);
  if (st != MK_OK) { err = std::string("mongrel_kv_security_error: ") + mk_status_str(st); return false; }
  out.has_manifest = has_m;
  if (has_m && out.manifest.has_system_prompt_sha256 && out.manifest.system_prompt_sha256.len > 0u) {
    std::string msys(out.manifest.system_prompt_sha256.ptr, out.manifest.system_prompt_sha256.len);
    if (!req_sys_sha.empty() && !mk_ct_eq_hex32(msys.c_str(), req_sys_sha.c_str())) {
      err = "mongrel_kv_security_error: system_prompt_sha256 disagrees with manifest";
      return false;
    }
    if (!sp.expected_system_prompt_sha256.empty() && !mk_ct_eq_hex32(msys.c_str(), sp.expected_system_prompt_sha256.c_str())) {
      err = "mongrel_kv_security_error: request expected_system_prompt_sha256 disagrees with manifest";
      return false;
    }
  }
  if (has_m && !sp.expected_base_fingerprint.empty()) {
    if (!out.manifest.has_base_fingerprint || !out.manifest.base_fingerprint.has_vo_basis_sha256 ||
        out.manifest.base_fingerprint.vo_basis_sha256.len == 0u) {
      err = "mongrel_kv_security_error: manifest missing base_fingerprint.vo_basis_sha256";
      return false;
    }
    std::string mvo(out.manifest.base_fingerprint.vo_basis_sha256.ptr, out.manifest.base_fingerprint.vo_basis_sha256.len);
    if (!mk_ct_eq_hex32(mvo.c_str(), sp.expected_base_fingerprint.c_str())) {
      err = "mongrel_kv_security_error: request expected_base_fingerprint disagrees with manifest";
      return false;
    }
  }
  return true;
}

inline bool verify_salt(const std::string &tenant, uint32_t start_pos, const std::string &sys_sha,
                        const std::string &base_fp, const std::vector<std::string> &shas,
                        const std::string &expected_salt, std::string &err) {
  if (expected_salt.size() != 10u + MK_SHA256_HEX_LEN || expected_salt.rfind("mongrelkv:", 0) != 0) {
    err = "mongrel_kv_security_error: missing or malformed mongrelkv:<64-hex> isolation salt";
    return false;
  }
  uint8_t dummy_dig[MK_SHA256_BYTES];
  if (mk_hex_decode_32(expected_salt.c_str() + 10u, dummy_dig) != MK_OK) {
    err = "mongrel_kv_security_error: malformed hex digest in isolation salt";
    return false;
  }
  std::vector<const char *> ptrs;
  ptrs.reserve(shas.size());
  for (const auto &s : shas) ptrs.push_back(s.c_str());
  char salt[MK_CACHE_SALT_BUF_LEN];
  const mk_status_t st = mk_derive_cache_salt(
      tenant.c_str(), start_pos,
      sys_sha.empty() ? nullptr : sys_sha.c_str(),
      base_fp.empty() ? nullptr : base_fp.c_str(),
      ptrs.data(), ptrs.size(), salt);
  if (st != MK_OK) { err = std::string("mongrel_kv_security_error: ") + mk_status_str(st); return false; }
  if (!mk_ct_eq(expected_salt.data(), salt, 10u + MK_SHA256_HEX_LEN)) {
    err = "mongrel_kv_security_error: isolation salt mismatch between frontend and CUDA engine";
    return false;
  }
  return true;
}

inline bool narrow_bf16_vec(const float *src, size_t n, std::vector<uint16_t> &dst, std::string &err) {
  dst.resize(n);
  for (size_t i = 0; i < n; ++i) {
    if (mk_f32_to_bf16_finite(src[i], &dst[i]) != MK_OK) {
      err = "invalid_mongrel_kv_page: non-finite value during BF16 narrowing";
      return false;
    }
  }
  return true;
}

// Live CUDA GPU hydration target descriptor for Qwen4 / Flash-Next (fn_model.cu exact layouts).
struct FnGpuTarget {
  int n_layers = 0, hidden = 0, vocab = 0, page_tokens = 64, max_ctx = 131072;
  int att_kvh = 2, att_d = 256, idx_d = 128, qsa_ratio = 4, hc = 4, ple_hist = 9, ple_conv_k = 4, ple_ngram = 3, ple_index = 1, eos = 248044;
  int gdn_nk = 16, gdn_nv = 32, gdn_dk = 128, gdn_dv = 128, gdn_dconv = 4;
  int full_attn_interval = 4;
  std::vector<int> qsa_layers; // optional explicit QSA layer IDs (empty -> (lid + 1) % full_attn_interval == 0)
  bool kv8 = false;
  int state_dtype = 0; // 0 = fp32 (required)
  bool has_mtp = false;
  std::vector<void *> kc, vc;     // [n_qsa (+1 mtp)] device [n_pages][att_kvh][page_tokens][att_d] bf16
  std::vector<void *> idxk, cbk;  // [n_qsa (+1 mtp)] device [n_pages][page_tokens][idx_d], [n_pages][page_tokens/4][idx_d] bf16
  std::vector<void *> gstate;     // [n_gdn] device [NS][gdn_nv][gdn_dk][gdn_dv] fp32
  std::vector<void *> cstate;     // [n_gdn] device [NS][3][gdn_conv] bf16
  void *ple_cs = nullptr;         // device [NS][ple_hist][hc * hidden] bf16
  void *mtp_prev = nullptr;       // optional device [NS][hc * hidden] bf16
  cudaStream_t st = nullptr;
};

inline bool hydrate_fn_gpu(const Policy &pol, const FnGpuTarget &t, int slot, const std::vector<int> &pages,
                           const std::vector<CudaMongrelKvPageSpec> &specs, const std::string &req_sys_sha,
                           const std::string &req_salt, int &out_end_pos, std::vector<int> &out_toks,
                           int out_ple_tok[2], std::vector<uint16_t> &out_mtp_h, std::string &err) {
  if (!pol.enabled()) { err = "mongrel_kv_disabled: set INFERD_MONGREL_KV_DIR"; return false; }
  if (specs.size() != 1u) { err = "invalid_mongrel_kv_request: MHSP requires exactly one page"; return false; }
  if (specs[0].has_pos_offset && specs[0].pos_offset != 0u) { err = "invalid_mongrel_kv_page: MHSP requires pos_offset == 0"; return false; }
  if (t.kv8) { err = "unsupported_mongrel_kv_runtime: CUDA FN MHSP hydration requires BF16 KV (KV8=0)"; return false; }
  if (t.state_dtype != 0) { err = "unsupported_mongrel_kv_runtime: MHSP requires FP32 GDN state (STATE=fp32)"; return false; }

  VerifiedBundle b;
  if (!load_and_verify_bundle(pol, specs[0], true, req_sys_sha, b, err)) return false;
  if (mk_detect_format(b.blob.data(), b.blob.size()) != MK_FORMAT_MHSP) {
    err = "unsupported_mongrel_kv_architecture: Qwen4/Flash-Next CUDA engine requires MHSP page";
    return false;
  }
  mk_mhsp_page_t pg{};
  const mk_status_t dst = mk_mhsp_decode(b.blob.data(), b.blob.size(), &pg);
  if (dst != MK_OK) { err = std::string("invalid_mongrel_kv_page: ") + mk_status_str(dst); return false; }
  struct PgFree { mk_mhsp_page_t *p; ~PgFree() { mk_mhsp_page_free(p); } } guard{&pg};

  // Verify hybrid envelope fingerprints & tok_hist bounds + SHA256.
  auto chk_dig = [&](const uint8_t act[32], const std::string &want, const char *lbl) -> bool {
    if (want.empty()) return true;
    uint8_t exp[32];
    if (mk_hex_decode_32(want.c_str(), exp) != MK_OK || !mk_ct_eq(act, exp, 32u)) {
      err = std::string("mongrel_kv_security_error: MHSP ") + lbl + " mismatch";
      return false;
    }
    return true;
  };
  if (b.has_manifest && b.manifest.has_captured_token_origin && b.manifest.captured_token_origin != 0u) {
    err = "mongrel_kv_security_error: hybrid manifest captured_token_origin must be 0 or absent";
    return false;
  }
  if (b.has_manifest && b.manifest.has_prefix_token_sha256 && b.manifest.prefix_token_sha256.len > 0u) {
    std::string mp(b.manifest.prefix_token_sha256.ptr, b.manifest.prefix_token_sha256.len);
    if (!chk_dig(pg.envelope.prefix_token_sha256, mp, "manifest prefix_token_sha256")) return false;
  }
  if (!chk_dig(pg.envelope.model_fingerprint, specs[0].expected_model_fingerprint, "model_fingerprint") ||
      !chk_dig(pg.envelope.tokenizer_fingerprint, specs[0].expected_tokenizer_fingerprint, "tokenizer_fingerprint") ||
      !chk_dig(pg.envelope.adapter_fingerprint, specs[0].expected_adapter_fingerprint, "adapter_fingerprint") ||
      !chk_dig(pg.envelope.prefix_token_sha256, specs[0].expected_prefix_token_sha256, "prefix_token_sha256")) {
    return false;
  }
  const auto &h = pg.header;
  const uint32_t n_pos = pg.envelope.n_pos;
  if (n_pos > static_cast<uint32_t>(t.max_ctx)) { err = "invalid_mongrel_kv_page: MHSP n_pos exceeds max_ctx"; return false; }
  if (h.hidden != static_cast<uint32_t>(t.hidden) || h.n_layers != static_cast<uint32_t>(t.n_layers) ||
      h.n_kv_heads != static_cast<uint32_t>(t.att_kvh) || h.head_dim != static_cast<uint32_t>(t.att_d) ||
      h.idx_hd != static_cast<uint32_t>(t.idx_d) || h.idx_kpool != static_cast<uint32_t>(t.qsa_ratio) ||
      h.hc != static_cast<uint32_t>(t.hc) || h.ple_index != static_cast<uint32_t>(t.ple_index) ||
      h.ple_conv_k != static_cast<uint32_t>(t.ple_conv_k) || h.ple_ngram != static_cast<uint32_t>(t.ple_ngram) ||
      t.ple_hist <= 0 || h.ple_conv_k < 1u ||
      static_cast<uint64_t>(h.ple_conv_k - 1u) * static_cast<uint64_t>(h.ple_ngram) != static_cast<uint64_t>(t.ple_hist) ||
      h.gdn_nk != static_cast<uint32_t>(t.gdn_nk) || h.gdn_nv != static_cast<uint32_t>(t.gdn_nv) ||
      h.gdn_dk != static_cast<uint32_t>(t.gdn_dk) || h.gdn_dv != static_cast<uint32_t>(t.gdn_dv) ||
      h.gdn_dconv != static_cast<uint32_t>(t.gdn_dconv) || h.vocab != static_cast<uint32_t>(t.vocab)) {
    err = "unsupported_mongrel_kv_architecture: MHSP geometry disagrees with CUDA FN model";
    return false;
  }
  if (n_pos > 0u) {
    if (!pg.tok_hist || pg.tok_hist_len != n_pos) { err = "invalid_mongrel_kv_page: MHSP tok_hist mismatch"; return false; }
    mk_sha256_ctx_t sc; mk_sha256_init(&sc);
    for (size_t i = 0; i < pg.tok_hist_len; ++i) {
      if (pg.tok_hist[i] < 0 || pg.tok_hist[i] >= t.vocab) { err = "invalid_mongrel_kv_page: tok_hist OOB"; return false; }
      const uint32_t u = static_cast<uint32_t>(pg.tok_hist[i]);
      const uint8_t le[4] = {uint8_t(u), uint8_t(u >> 8), uint8_t(u >> 16), uint8_t(u >> 24)};
      mk_sha256_update(&sc, le, 4u);
    }
    uint8_t td[32]; mk_sha256_final(&sc, td);
    if (!mk_ct_eq(td, pg.envelope.prefix_token_sha256, 32u)) {
      err = "mongrel_kv_security_error: MHSP prefix_token_sha256 disagrees with tok_hist";
      return false;
    }
  }
  std::string eff_sys = !req_sys_sha.empty()
                            ? req_sys_sha
                            : (pol.expected_system_prompt_sha256 ? *pol.expected_system_prompt_sha256 : std::string());
  if (eff_sys.empty() && b.has_manifest && b.manifest.has_system_prompt_sha256 &&
      b.manifest.system_prompt_sha256.len > 0u) {
    eff_sys.assign(b.manifest.system_prompt_sha256.ptr, b.manifest.system_prompt_sha256.len);
  }
  std::string eff_fp = pol.expected_base_fingerprint ? *pol.expected_base_fingerprint : specs[0].expected_base_fingerprint;
  if (eff_fp.empty() && b.has_manifest && b.manifest.has_base_fingerprint && b.manifest.base_fingerprint.has_vo_basis_sha256) {
    eff_fp.assign(b.manifest.base_fingerprint.vo_basis_sha256.ptr, b.manifest.base_fingerprint.vo_basis_sha256.len);
  }
  if (!verify_salt(specs[0].tenant_id, 0u, eff_sys, eff_fp, {b.sha256}, req_salt, err)) return false;

  const size_t page_toks = static_cast<size_t>(t.page_tokens);
  const size_t need_pages = (static_cast<size_t>(n_pos) + page_toks - 1u) / page_toks;
  if (pages.size() < need_pages) { err = "invalid_mongrel_kv_page: insufficient allocated CUDA KV pages"; return false; }

  // Upload QSA KV + indexer + GDN conv/FP32 state via cudaMemcpyAsync!
  const size_t gdn_conv_dim = 2u * static_cast<size_t>(t.gdn_nk) * static_cast<size_t>(t.gdn_dk) +
                              static_cast<size_t>(t.gdn_nv) * static_cast<size_t>(t.gdn_dv);
  const size_t gdn_s_elems = static_cast<size_t>(t.gdn_nv) * static_cast<size_t>(t.gdn_dk) * static_cast<size_t>(t.gdn_dv);
  const size_t hcw = static_cast<size_t>(t.hc) * static_cast<size_t>(t.hidden);
  const size_t kv_page_elems = static_cast<size_t>(t.att_kvh) * page_toks * static_cast<size_t>(t.att_d);
  const size_t idx_page_elems = page_toks * static_cast<size_t>(t.idx_d);
  const size_t cbk_page_elems = static_cast<size_t>(t.page_tokens / t.qsa_ratio) * static_cast<size_t>(t.idx_d);

  const int interval = t.full_attn_interval > 0 ? t.full_attn_interval : 4;
  std::vector<int> qsa_idx(t.n_layers, -1), gdn_idx(t.n_layers, -1);
  int q_ord = 0, g_ord = 0;
  for (int lid = 0; lid < t.n_layers; ++lid) {
    const bool is_qsa = !t.qsa_layers.empty()
                            ? (std::find(t.qsa_layers.begin(), t.qsa_layers.end(), lid) != t.qsa_layers.end())
                            : ((lid + 1) % interval == 0);
    if (is_qsa) qsa_idx[lid] = q_ord++;
    else gdn_idx[lid] = g_ord++;
  }
  if (h.n_qsa != static_cast<uint32_t>(q_ord) || h.n_gdn != static_cast<uint32_t>(g_ord)) {
    err = "unsupported_mongrel_kv_architecture: MHSP n_qsa/n_gdn disagrees with CUDA FN schedule";
    return false;
  }

  // Phase 1: pre-validate & stage ALL host tensors BEFORE issuing any GPU copy (100% atomic on error).
  struct StagedQsa {
    size_t kvi = 0u;
    std::vector<uint16_t> kh, vh, idx, cbk; // [need_pages * elems]
  };
  struct StagedGdn {
    size_t gi = 0u;
    bool has_state = false;
    bool has_conv = false;
    std::vector<float> state;
    std::vector<uint16_t> conv;
  };
  std::vector<StagedQsa> staged_qsa;
  std::vector<StagedGdn> staged_gdn;
  std::vector<bool> seen_layer(static_cast<size_t>(t.n_layers), false);
  int seen_qsa = 0, seen_gdn = 0;
  bool seen_mtp = false;
  for (size_t i = 0; i < pg.n_layer_rows; ++i) {
    const auto &l = pg.layers[i];
    if (l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
      if (h.has_mtp == 0u) { err = "invalid_mongrel_kv_page: MTP layer row present while has_mtp == 0"; return false; }
      if (seen_mtp) { err = "invalid_mongrel_kv_page: duplicate MTP layer row in MHSP"; return false; }
      if (l.row.presence & MK_MHSP_PRESENCE_INDEXER) {
        err = "invalid_mongrel_kv_page: MTP layer must not carry PRESENCE_INDEXER";
        return false;
      }
      seen_mtp = true;
      if (!l.k_bytes || !l.v_bytes) { err = "invalid_mongrel_kv_page: MHSP MTP missing K/V"; return false; }
    } else if (l.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
      if (l.row.layer_id >= static_cast<uint32_t>(t.n_layers) || qsa_idx[l.row.layer_id] < 0) {
        err = "unsupported_mongrel_kv_architecture: QSA layer_id disagrees with CUDA FN schedule";
        return false;
      }
      if (seen_layer[l.row.layer_id]) { err = "invalid_mongrel_kv_page: duplicate QSA layer_id in MHSP"; return false; }
      seen_layer[l.row.layer_id] = true;
      ++seen_qsa;
      const size_t kvi = static_cast<size_t>(qsa_idx[l.row.layer_id]);
      if (kvi >= t.kc.size() || kvi >= t.vc.size() || kvi >= t.idxk.size() || kvi >= t.cbk.size()) {
        err = "unsupported_mongrel_kv_architecture: QSA layer_id OOB";
        return false;
      }
      if (!l.k_bytes || !l.v_bytes) { err = "invalid_mongrel_kv_page: MHSP QSA missing K/V"; return false; }
      if ((n_pos > 0u || l.row.n_pool > 0u) && !l.indexer_ring) {
        err = "invalid_mongrel_kv_page: MHSP QSA missing required indexer ring";
        return false;
      }
      if (l.indexer_ring) {
        if (l.indexer_ring_len != MK_MHSP_INDEXER_RING_ENTRIES * static_cast<size_t>(t.idx_d)) {
          err = "invalid_mongrel_kv_page: MHSP indexer ring length disagrees with 64 * idx_hd";
          return false;
        }
        if (l.row.pool_stride < 1u || l.row.pool_stride > 64u ||
            l.row.pool_stride != static_cast<uint32_t>(t.qsa_ratio)) {
          err = "unsupported_mongrel_kv_architecture: MHSP QSA pool_stride disagrees with CUDA FN qsa_ratio";
          return false;
        }
      }
      if (l.row.n_pool > 0u &&
          (!l.indexer_pooled_keys || l.indexer_pooled_len != static_cast<size_t>(l.row.n_pool) * static_cast<size_t>(t.idx_d))) {
        err = "invalid_mongrel_kv_page: MHSP indexer pooled keys length mismatch";
        return false;
      }
    } else if (l.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
      if (l.row.layer_id >= static_cast<uint32_t>(t.n_layers) || gdn_idx[l.row.layer_id] < 0) {
        err = "unsupported_mongrel_kv_architecture: GDN layer_id disagrees with CUDA FN schedule";
        return false;
      }
      if (seen_layer[l.row.layer_id]) { err = "invalid_mongrel_kv_page: duplicate GDN layer_id in MHSP"; return false; }
      seen_layer[l.row.layer_id] = true;
      ++seen_gdn;
      const size_t gi = static_cast<size_t>(gdn_idx[l.row.layer_id]);
      if (gi >= t.gstate.size() || gi >= t.cstate.size()) {
        err = "unsupported_mongrel_kv_architecture: GDN layer_id OOB";
        return false;
      }
      if (n_pos > 0u && (!l.gdn_state || !l.gdn_conv_state || l.gdn_state_len != gdn_s_elems ||
                         l.gdn_conv_len != size_t{3} * gdn_conv_dim)) {
        err = "invalid_mongrel_kv_page: MHSP GDN state size mismatch";
        return false;
      }
    } else {
      err = "invalid_mongrel_kv_page: unknown MHSP layer_type";
      return false;
    }
  }
  if (seen_qsa != q_ord || seen_gdn != g_ord) {
    err = "unsupported_mongrel_kv_architecture: MHSP layer coverage incomplete for CUDA FN schedule";
    return false;
  }
  if (t.has_mtp && t.kc.size() <= static_cast<size_t>(q_ord)) {
    err = "unsupported_mongrel_kv_architecture: CUDA FN MTP KV buffer missing";
    return false;
  }

  for (size_t i = 0; i < pg.n_layer_rows; ++i) {
    const auto &l = pg.layers[i];
    if (l.row.layer_type == MK_MHSP_LAYER_TYPE_QSA || l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
      const bool is_mtp = l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP;
      if (is_mtp && !t.has_mtp) continue;
      StagedQsa sq;
      sq.kvi = is_mtp ? (t.kc.size() - 1u) : static_cast<size_t>(qsa_idx[l.row.layer_id]);
      const size_t n = size_t{n_pos} * t.att_kvh * t.att_d;
      std::vector<float> kt(n), vt(n);
      if (n > 0u) {
        if (mk_hybrid_kv_dequantize(l.k_bytes, l.kv_bytes_len, h.kv_type, n_pos, h.n_kv_heads, h.head_dim, kt.data(), n) != MK_OK ||
            mk_hybrid_kv_dequantize(l.v_bytes, l.kv_bytes_len, h.kv_type, n_pos, h.n_kv_heads, h.head_dim, vt.data(), n) != MK_OK) {
          err = "invalid_mongrel_kv_page: MHSP K/V dequantize failed";
          return false;
        }
      }
      sq.kh.assign(need_pages * kv_page_elems, 0u);
      sq.vh.assign(need_pages * kv_page_elems, 0u);
      sq.idx.assign(need_pages * idx_page_elems, 0u);
      sq.cbk.assign(need_pages * cbk_page_elems, 0u);
      for (size_t pi = 0; pi < need_pages; ++pi) {
        uint16_t *kh_page = sq.kh.data() + pi * kv_page_elems;
        uint16_t *vh_page = sq.vh.data() + pi * kv_page_elems;
        uint16_t *idx_page = sq.idx.data() + pi * idx_page_elems;
        uint16_t *cbk_page = sq.cbk.data() + pi * cbk_page_elems;
        const uint32_t base_pos = static_cast<uint32_t>(pi * page_toks);
        for (int off = 0; off < t.page_tokens; ++off) {
          const uint32_t pos = base_pos + static_cast<uint32_t>(off);
          if (pos >= n_pos) break;
          for (int kh = 0; kh < t.att_kvh; ++kh) {
            std::vector<uint16_t> rk, rv;
            if (!narrow_bf16_vec(kt.data() + (static_cast<size_t>(pos) * static_cast<size_t>(t.att_kvh) + static_cast<size_t>(kh)) * static_cast<size_t>(t.att_d), static_cast<size_t>(t.att_d), rk, err) ||
                !narrow_bf16_vec(vt.data() + (static_cast<size_t>(pos) * static_cast<size_t>(t.att_kvh) + static_cast<size_t>(kh)) * static_cast<size_t>(t.att_d), static_cast<size_t>(t.att_d), rv, err)) return false;
            const size_t dst_off = (static_cast<size_t>(kh) * page_toks + static_cast<size_t>(off)) * static_cast<size_t>(t.att_d);
            std::memcpy(kh_page + dst_off, rk.data(), rk.size() * 2u);
            std::memcpy(vh_page + dst_off, rv.data(), rv.size() * 2u);
          }
        }
        if (l.indexer_ring && l.row.pool_stride > 0u) {
          const uint32_t rem = n_pos % l.row.pool_stride;
          const uint32_t tbase = n_pos - rem;
          for (uint32_t m = 0; m < rem; ++m) {
            const uint32_t pos = tbase + m;
            if (pos < base_pos || pos >= base_pos + static_cast<uint32_t>(t.page_tokens)) continue;
            const size_t rslot = pos & (MK_MHSP_INDEXER_RING_ENTRIES - 1u);
            std::vector<uint16_t> ri;
            if (!narrow_bf16_vec(l.indexer_ring + rslot * static_cast<size_t>(t.idx_d), static_cast<size_t>(t.idx_d), ri, err)) return false;
            std::memcpy(idx_page + static_cast<size_t>(pos - base_pos) * static_cast<size_t>(t.idx_d), ri.data(), ri.size() * 2u);
          }
        }
        if (l.indexer_pooled_keys && l.row.n_pool > 0u) {
          const uint32_t gpp = static_cast<uint32_t>(t.page_tokens / t.qsa_ratio);
          const uint32_t g0 = static_cast<uint32_t>(pi) * gpp;
          for (uint32_t g = 0; g < gpp; ++g) {
            const uint32_t gi = g0 + g;
            if (gi >= l.row.n_pool) break;
            std::vector<uint16_t> rc;
            if (!narrow_bf16_vec(l.indexer_pooled_keys + static_cast<size_t>(gi) * static_cast<size_t>(t.idx_d), static_cast<size_t>(t.idx_d), rc, err)) return false;
            std::memcpy(cbk_page + static_cast<size_t>(g) * static_cast<size_t>(t.idx_d), rc.data(), rc.size() * 2u);
          }
        }
      }
      staged_qsa.push_back(std::move(sq));
    } else if (l.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
      StagedGdn sg;
      sg.gi = static_cast<size_t>(gdn_idx[l.row.layer_id]);
      if (l.gdn_state) {
        // Canonical MHSP stores GDN state in [NV, DV, DK]; CUDA FN kernels.cu / gdn_chunk.cu store [NS, NV, DK, DV].
        const size_t nv = static_cast<size_t>(t.gdn_nv);
        const size_t dk = static_cast<size_t>(t.gdn_dk);
        const size_t dv = static_cast<size_t>(t.gdn_dv);
        sg.state.resize(gdn_s_elems);
        for (size_t h_i = 0; h_i < nv; ++h_i) {
          for (size_t v_i = 0; v_i < dv; ++v_i) {
            for (size_t k_i = 0; k_i < dk; ++k_i) {
              const float val = l.gdn_state[(h_i * dv + v_i) * dk + k_i];
              if (!std::isfinite(val)) { err = "invalid_mongrel_kv_page: non-finite GDN state"; return false; }
              sg.state[(h_i * dk + k_i) * dv + v_i] = val;
            }
          }
        }
        sg.has_state = true;
      }
      if (l.gdn_conv_state) {
        if (!narrow_bf16_vec(l.gdn_conv_state, l.gdn_conv_len, sg.conv, err)) return false;
        sg.has_conv = true;
      }
      staged_gdn.push_back(std::move(sg));
    }
  }

  std::vector<uint16_t> ple_buf;
  if (t.ple_cs) {
    const size_t ple_elems = static_cast<size_t>(t.ple_hist) * hcw;
    ple_buf.assign(ple_elems, 0u);
    if (pg.ple_conv && pg.ple_conv_len > 0u) {
      std::vector<uint16_t> pc;
      if (!narrow_bf16_vec(pg.ple_conv, pg.ple_conv_len, pc, err)) return false;
      if (pc.size() != ple_elems) { err = "invalid_mongrel_kv_page: ple_conv size disagrees with PLE_HIST * HCW"; return false; }
      std::memcpy(ple_buf.data(), pc.data(), pc.size() * 2u);
    }
  }
  std::vector<uint16_t> staged_mtp_h;
  if (t.has_mtp && t.mtp_prev && seen_mtp && pg.last_h_nextn && pg.last_h_nextn_len == hcw) {
    if (!narrow_bf16_vec(pg.last_h_nextn, hcw, staged_mtp_h, err)) return false;
  }

  // Phase 2: all validation and BF16 narrowing succeeded — upload staged tensors to GPU.
  for (const auto &sq : staged_qsa) {
    for (size_t pi = 0; pi < need_pages; ++pi) {
      const size_t dp = static_cast<size_t>(pages[pi]);
      if (cudaMemcpyAsync(static_cast<uint8_t *>(t.kc[sq.kvi]) + dp * kv_page_elems * 2u,
                          sq.kh.data() + pi * kv_page_elems, kv_page_elems * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess ||
          cudaMemcpyAsync(static_cast<uint8_t *>(t.vc[sq.kvi]) + dp * kv_page_elems * 2u,
                          sq.vh.data() + pi * kv_page_elems, kv_page_elems * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess ||
          cudaMemcpyAsync(static_cast<uint8_t *>(t.idxk[sq.kvi]) + dp * idx_page_elems * 2u,
                          sq.idx.data() + pi * idx_page_elems, idx_page_elems * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess ||
          cudaMemcpyAsync(static_cast<uint8_t *>(t.cbk[sq.kvi]) + dp * cbk_page_elems * 2u,
                          sq.cbk.data() + pi * cbk_page_elems, cbk_page_elems * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess) {
        err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading MHSP QSA page";
        return false;
      }
    }
  }
  for (const auto &sg : staged_gdn) {
    if (sg.has_state) {
      if (cudaMemcpyAsync(static_cast<uint8_t *>(t.gstate[sg.gi]) + static_cast<size_t>(slot) * gdn_s_elems * 4u,
                          sg.state.data(), gdn_s_elems * 4u, cudaMemcpyHostToDevice, t.st) != cudaSuccess) {
        err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading GDN FP32 state";
        return false;
      }
    } else if (cudaMemsetAsync(static_cast<uint8_t *>(t.gstate[sg.gi]) + static_cast<size_t>(slot) * gdn_s_elems * 4u,
                               0, gdn_s_elems * 4u, t.st) != cudaSuccess) {
      err = "mongrel_kv_io_error: cudaMemsetAsync failed clearing GDN FP32 state";
      return false;
    }
    if (sg.has_conv) {
      if (cudaMemcpyAsync(static_cast<uint8_t *>(t.cstate[sg.gi]) + static_cast<size_t>(slot) * sg.conv.size() * 2u,
                          sg.conv.data(), sg.conv.size() * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess) {
        err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading GDN conv state";
        return false;
      }
    } else if (cudaMemsetAsync(static_cast<uint8_t *>(t.cstate[sg.gi]) + static_cast<size_t>(slot) * size_t{3} * gdn_conv_dim * 2u,
                               0, size_t{3} * gdn_conv_dim * 2u, t.st) != cudaSuccess) {
      err = "mongrel_kv_io_error: cudaMemsetAsync failed clearing GDN conv state";
      return false;
    }
  }

  // Zero unused MTP KV pages if model has MTP enabled but page did not provide an MTP layer.
  if (t.has_mtp && !seen_mtp) {
    const size_t mtp_i = t.kc.size() - 1u;
    for (size_t pi = 0; pi < need_pages; ++pi) {
      const size_t dp = static_cast<size_t>(pages[pi]);
      if (cudaMemsetAsync(static_cast<uint8_t *>(t.kc[mtp_i]) + dp * kv_page_elems * 2u, 0, kv_page_elems * 2u, t.st) != cudaSuccess ||
          cudaMemsetAsync(static_cast<uint8_t *>(t.vc[mtp_i]) + dp * kv_page_elems * 2u, 0, kv_page_elems * 2u, t.st) != cudaSuccess ||
          cudaMemsetAsync(static_cast<uint8_t *>(t.idxk[mtp_i]) + dp * idx_page_elems * 2u, 0, idx_page_elems * 2u, t.st) != cudaSuccess ||
          cudaMemsetAsync(static_cast<uint8_t *>(t.cbk[mtp_i]) + dp * cbk_page_elems * 2u, 0, cbk_page_elems * 2u, t.st) != cudaSuccess) {
        err = "mongrel_kv_io_error: cudaMemsetAsync failed clearing unused MTP KV pages";
        return false;
      }
    }
  }

  if (t.ple_cs) {
    if (cudaMemcpyAsync(static_cast<uint8_t *>(t.ple_cs) + static_cast<size_t>(slot) * ple_buf.size() * 2u,
                        ple_buf.data(), ple_buf.size() * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess) {
      err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading PLE conv state";
      return false;
    }
  }
  out_mtp_h = std::move(staged_mtp_h);
  if (t.has_mtp && t.mtp_prev) {
    if (!out_mtp_h.empty()) {
      if (cudaMemcpyAsync(static_cast<uint8_t *>(t.mtp_prev) + static_cast<size_t>(slot) * hcw * 2u, out_mtp_h.data(),
                          hcw * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess) {
        err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading MTP hidden";
        return false;
      }
    } else if (cudaMemsetAsync(static_cast<uint8_t *>(t.mtp_prev) + static_cast<size_t>(slot) * hcw * 2u, 0,
                               hcw * 2u, t.st) != cudaSuccess) {
      err = "mongrel_kv_io_error: cudaMemsetAsync failed clearing unused MTP hidden";
      return false;
    }
  }
  if (cudaStreamSynchronize(t.st) != cudaSuccess) {
    err = "mongrel_kv_io_error: cudaStreamSynchronize failed after MHSP upload";
    return false;
  }

  out_end_pos = static_cast<int>(n_pos);
  out_toks.resize(n_pos);
  for (uint32_t i = 0; i < n_pos; ++i) out_toks[i] = static_cast<int>(pg.tok_hist[i]);
  out_ple_tok[0] = n_pos >= 2u ? out_toks[n_pos - 2u] : t.eos;
  out_ple_tok[1] = n_pos >= 1u ? out_toks[n_pos - 1u] : t.eos;
  return true;
}

// Live CUDA GPU hydration target descriptor for Muse Glimmer 1.5 30B (gl_model.cu exact layouts).
struct GlGpuTarget {
  int n_layers = 52, hkv = 2, dh = 128, kpage = 256, max_ctx = 131072, max_slots = 1, ring_cap = 2048, max_rows = 2048;
  std::vector<uint8_t *> kc, vc; // per layer: global [n_pages][kpage][hkv*dh] bf16
  std::vector<int> sidx;         // layer -> sliding idx (-1 = global)
  uint8_t *ringk = nullptr, *ringv = nullptr;
  cudaStream_t st = nullptr;
};

inline bool hydrate_gl_gpu(const Policy &pol, const GlGpuTarget &t, int slot, const std::vector<int> &pages,
                           const std::vector<CudaMongrelKvPageSpec> &specs, const std::string &req_sys_sha,
                           const std::string &req_salt, int &out_end_pos, std::vector<int> &out_toks,
                           int &out_swa_min_pos, std::string &err) {
  if (!pol.enabled()) { err = "mongrel_kv_disabled: set INFERD_MONGREL_KV_DIR"; return false; }
  if (specs.empty() || specs.size() > 16u) { err = "invalid_mongrel_kv_request: invalid page count"; return false; }

  std::vector<VerifiedBundle> bundles;
  std::vector<mk_mkkv_page_t> parsed;
  struct Cleanup { std::vector<mk_mkkv_page_t> *v; ~Cleanup() { for (auto &p : *v) mk_mkkv_page_free(&p); } } cg{&parsed};
  bundles.reserve(specs.size());
  parsed.reserve(specs.size());

  uint32_t start_pos = specs[0].has_pos_offset ? specs[0].pos_offset : 0u;
  if (start_pos != 0u) {
    err = "invalid_mongrel_kv_page: CUDA GL hydration requires pos_offset == 0 (no unprefilled prefix gap)";
    return false;
  }
  uint32_t cursor = start_pos;
  std::vector<uint16_t> common_lids;
  size_t total_global = 0u, total_swa = 0u;
  for (int l = 0; l < t.n_layers; ++l) { if (t.sidx[l] < 0) ++total_global; else ++total_swa; }
  size_t page_swa_cnt = 0u;

  for (size_t i = 0; i < specs.size(); ++i) {
    if (specs[i].tenant_id != specs[0].tenant_id) { err = "mongrel_kv_security_error: cross-tenant MKKV composition"; return false; }
    VerifiedBundle b;
    if (!load_and_verify_bundle(pol, specs[i], false, req_sys_sha, b, err)) return false;
    if (mk_detect_format(b.blob.data(), b.blob.size()) != MK_FORMAT_MKKV) {
      err = "unsupported_mongrel_kv_architecture: Muse-Glimmer CUDA engine requires MKKV page";
      return false;
    }
    mk_mkkv_page_t pg{};
    if (mk_status_t st = mk_mkkv_parse(b.blob.data(), b.blob.size(), pol.strict_bolt_geometry ? 1 : 0, &pg); st != MK_OK) {
      err = std::string("invalid_mongrel_kv_page: ") + mk_status_str(st);
      return false;
    }
    parsed.push_back(pg);
    if (i > 0u && specs[i].has_pos_offset && specs[i].pos_offset != cursor) {
      err = "invalid_mongrel_kv_page: composed MKKV pos_offset not contiguous";
      return false;
    }
    const uint32_t p_orig = (b.has_manifest && b.manifest.has_captured_token_origin) ? b.manifest.captured_token_origin : 0u;
    const int64_t delta = static_cast<int64_t>(cursor) - static_cast<int64_t>(p_orig);
    if (pg.n_kv_heads != static_cast<uint16_t>(t.hkv)) {
      err = "unsupported_mongrel_kv_architecture: MKKV n_kv_heads disagrees with Muse-Glimmer";
      return false;
    }
    size_t cg_cnt = 0u, cs_cnt = 0u;
    std::vector<uint16_t> lids;
    for (uint16_t li = 0; li < pg.n_layers; ++li) {
      const auto &lv = pg.layers[li];
      if (lv.layer_id >= t.n_layers || lv.head_dim != static_cast<uint16_t>(t.dh)) {
        err = "unsupported_mongrel_kv_architecture: MKKV layer disagrees with Muse-Glimmer";
        return false;
      }
      const bool glob = t.sidx[lv.layer_id] < 0;
      if ((lv.is_global != 0u) != glob) { err = "unsupported_mongrel_kv_architecture: is_global mismatch"; return false; }
      if (!glob && delta != 0) { err = "invalid_mongrel_kv_page: SWA layer cannot be rebased"; return false; }
      if (glob) ++cg_cnt; else ++cs_cnt;
      lids.push_back(lv.layer_id);
    }
    if (cg_cnt != total_global || (cs_cnt != 0u && cs_cnt != total_swa)) {
      err = "unsupported_mongrel_kv_architecture: MKKV must cover all global layers and all-or-zero SWA layers";
      return false;
    }
    if (specs.size() > 1u && cs_cnt > 0u) {
      err = "invalid_mongrel_kv_page: multi-page MKKV stacking is forbidden when local SWA layers are present";
      return false;
    }
    page_swa_cnt = cs_cnt;
    std::sort(lids.begin(), lids.end());
    if (std::adjacent_find(lids.begin(), lids.end()) != lids.end()) {
      err = "invalid_mongrel_kv_page: duplicate layer_id in MKKV page";
      return false;
    }
    if (i == 0u) common_lids = lids;
    else if (lids != common_lids) { err = "invalid_mongrel_kv_page: composed MKKV layer sets differ"; return false; }
    if (pg.n_tokens > std::numeric_limits<uint32_t>::max() - cursor) {
      err = "invalid_mongrel_kv_page: MKKV token offset overflow";
      return false;
    }
    cursor += pg.n_tokens;
    if (cursor > static_cast<uint32_t>(t.max_ctx)) { err = "invalid_mongrel_kv_page: MKKV exceeds max_ctx"; return false; }
    bundles.push_back(std::move(b));
  }

  std::vector<std::string> shas;
  for (const auto &b : bundles) shas.push_back(b.sha256);
  std::string eff_sys = !req_sys_sha.empty()
                            ? req_sys_sha
                            : (pol.expected_system_prompt_sha256 ? *pol.expected_system_prompt_sha256 : std::string());
  if (eff_sys.empty() && bundles[0].has_manifest && bundles[0].manifest.has_system_prompt_sha256 &&
      bundles[0].manifest.system_prompt_sha256.len > 0u) {
    eff_sys.assign(bundles[0].manifest.system_prompt_sha256.ptr, bundles[0].manifest.system_prompt_sha256.len);
  }
  std::string eff_fp = pol.expected_base_fingerprint ? *pol.expected_base_fingerprint : specs[0].expected_base_fingerprint;
  if (eff_fp.empty() && bundles[0].has_manifest && bundles[0].manifest.has_base_fingerprint &&
      bundles[0].manifest.base_fingerprint.has_vo_basis_sha256) {
    eff_fp.assign(bundles[0].manifest.base_fingerprint.vo_basis_sha256.ptr,
                  bundles[0].manifest.base_fingerprint.vo_basis_sha256.len);
  }
  if (!verify_salt(specs[0].tenant_id, start_pos, eff_sys, eff_fp, shas, req_salt, err)) return false;

  const size_t kpage_sz = static_cast<size_t>(t.kpage);
  const size_t need_pages = (static_cast<size_t>(cursor) + kpage_sz - 1u) / kpage_sz;
  if (pages.size() < need_pages) { err = "invalid_mongrel_kv_page: insufficient allocated CUDA GL pages"; return false; }

  const size_t kvc = static_cast<size_t>(t.hkv) * static_cast<size_t>(t.dh);
  const size_t page_elems = kpage_sz * kvc;
  const size_t rowb_swa = kvc * 2u;
  const size_t ring_app_swa = (static_cast<size_t>(t.max_slots) * static_cast<size_t>(t.ring_cap) + static_cast<size_t>(t.max_rows)) * rowb_swa;

  // Phase 1: dequantize and narrow ALL layers on host BEFORE mutating any GPU buffers (100% atomic on error).
  struct StagedGlLayer {
    uint16_t lid = 0u;
    bool is_swa = false;
    std::vector<uint16_t> k, v;
  };
  std::vector<StagedGlLayer> staged_layers;
  staged_layers.reserve(common_lids.size());
  for (uint16_t lid : common_lids) {
    StagedGlLayer sl;
    sl.lid = lid;
    sl.is_swa = t.sidx[lid] >= 0;
    if (sl.is_swa) {
      if (!t.ringk || !t.ringv) continue;
      sl.k.assign(static_cast<size_t>(t.ring_cap) * kvc, 0u);
      sl.v.assign(static_cast<size_t>(t.ring_cap) * kvc, 0u);
      uint32_t wpos = start_pos;
      for (size_t pi = 0; pi < parsed.size(); ++pi) {
        const auto &pg = parsed[pi];
        size_t li = 0u;
        while (li < pg.n_layers && pg.layers[li].layer_id != lid) ++li;
        const size_t n = size_t{pg.n_tokens} * kvc;
        std::vector<float> kt(n), vt(n);
        if (mk_mkkv_dequantize_layer(&pg, li, kt.data(), vt.data(), n) != MK_OK) {
          err = "invalid_mongrel_kv_page: MKKV SWA dequantize failed";
          return false;
        }
        std::vector<uint16_t> kb, vb;
        if (!narrow_bf16_vec(kt.data(), n, kb, err) || !narrow_bf16_vec(vt.data(), n, vb, err)) return false;
        for (uint32_t tt = 0; tt < pg.n_tokens; ++tt) {
          const size_t rslot = static_cast<size_t>((wpos + tt) % static_cast<uint32_t>(t.ring_cap));
          std::memcpy(sl.k.data() + rslot * kvc, kb.data() + size_t{tt} * kvc, rowb_swa);
          std::memcpy(sl.v.data() + rslot * kvc, vb.data() + size_t{tt} * kvc, rowb_swa);
        }
        wpos += pg.n_tokens;
      }
    } else {
      sl.k.assign(need_pages * page_elems, 0u);
      sl.v.assign(need_pages * page_elems, 0u);
      uint32_t wpos = start_pos;
      for (size_t pi = 0; pi < parsed.size(); ++pi) {
        const auto &pg = parsed[pi];
        size_t li = 0u;
        while (li < pg.n_layers && pg.layers[li].layer_id != lid) ++li;
        const size_t n = size_t{pg.n_tokens} * kvc;
        std::vector<float> kt(n), vt(n);
        if (mk_mkkv_dequantize_layer(&pg, li, kt.data(), vt.data(), n) != MK_OK) {
          err = "invalid_mongrel_kv_page: MKKV dequantize failed";
          return false;
        }
        std::vector<uint16_t> kb, vb;
        if (!narrow_bf16_vec(kt.data(), n, kb, err) || !narrow_bf16_vec(vt.data(), n, vb, err)) return false;
        for (uint32_t tt = 0; tt < pg.n_tokens; ++tt) {
          const uint32_t pos = wpos + tt;
          const size_t dst_off = size_t{pos} * kvc;
          std::memcpy(sl.k.data() + dst_off, kb.data() + size_t{tt} * kvc, kvc * 2u);
          std::memcpy(sl.v.data() + dst_off, vb.data() + size_t{tt} * kvc, kvc * 2u);
        }
        wpos += pg.n_tokens;
      }
    }
    staged_layers.push_back(std::move(sl));
  }

  // Phase 2: zero sliding-window rings for this slot and upload all staged layers.
  if (t.ringk && t.ringv) {
    const size_t slot_off = static_cast<size_t>(slot) * static_cast<size_t>(t.ring_cap) * rowb_swa;
    const size_t slot_bytes = static_cast<size_t>(t.ring_cap) * rowb_swa;
    for (int l = 0; l < t.n_layers; ++l) {
      if (t.sidx[l] < 0) continue;
      const size_t loff = static_cast<size_t>(t.sidx[l]) * ring_app_swa + slot_off;
      if (cudaMemsetAsync(t.ringk + loff, 0, slot_bytes, t.st) != cudaSuccess ||
          cudaMemsetAsync(t.ringv + loff, 0, slot_bytes, t.st) != cudaSuccess) {
        err = "mongrel_kv_io_error: cudaMemsetAsync failed clearing Glimmer SWA ring";
        return false;
      }
    }
  }
  for (const auto &sl : staged_layers) {
    if (sl.is_swa) {
      const size_t loff = static_cast<size_t>(t.sidx[sl.lid]) * ring_app_swa +
                          static_cast<size_t>(slot) * static_cast<size_t>(t.ring_cap) * rowb_swa;
      if (cudaMemcpyAsync(t.ringk + loff, sl.k.data(), sl.k.size() * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess ||
          cudaMemcpyAsync(t.ringv + loff, sl.v.data(), sl.v.size() * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess) {
        err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading Glimmer SWA ring";
        return false;
      }
    } else {
      for (size_t pg_i = 0; pg_i < need_pages; ++pg_i) {
        const size_t dp = static_cast<size_t>(pages[pg_i]);
        if (cudaMemcpyAsync(t.kc[sl.lid] + dp * page_elems * 2u, sl.k.data() + pg_i * page_elems,
                            page_elems * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess ||
            cudaMemcpyAsync(t.vc[sl.lid] + dp * page_elems * 2u, sl.v.data() + pg_i * page_elems,
                            page_elems * 2u, cudaMemcpyHostToDevice, t.st) != cudaSuccess) {
          err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading Glimmer global KV page";
          return false;
        }
      }
    }
  }
  if (cudaStreamSynchronize(t.st) != cudaSuccess) {
    err = "mongrel_kv_io_error: cudaStreamSynchronize failed after MKKV upload";
    return false;
  }
  out_end_pos = static_cast<int>(cursor);
  out_toks.assign(static_cast<size_t>(cursor), 0);
  out_swa_min_pos = (page_swa_cnt == 0u) ? static_cast<int>(cursor) : 0;
  return true;
}

} // namespace inferd::cuda_mk
#endif

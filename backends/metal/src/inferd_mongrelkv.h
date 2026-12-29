// Opt-in MongrelKV v1/v2 binary page integration for inferd (disabled by default; fail closed).
// Consumes the canonical single-header C11 library <mongrelkv.h> directly — zero duplicated wire codec,
// manifest parser, canonical HMAC serializer, or isolation-salt logic.
// Bridges inferd's core::CacheView (BF16 / 8-bit KV8 paged KV, CacheKind::PagedWindow untouched SWA,
// CacheKind::PagedIndex QSA indexer chunks, CacheKind::SlotRecurrent GDN conv/FP32 ssm, CacheKind::SlotFixed PLE),
// Scheduler prefix/SSD isolation, and speculative rollback floors.
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <mongrelkv.h>

#include "core/cache.h"
#include "core/config.h"
#include "core/json.h"
#include "core/model.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace inferd::mongrelkv {

constexpr size_t kMaxManifestBytes = MK_MAX_MANIFEST_BYTES;
constexpr size_t kMaxHmacKeyFileBytes = 4096u;
constexpr int kAbsentBlock = -1;
constexpr uint32_t kBoltGlobalRopeDim = 128u;
constexpr double kBoltGlobalRopeBase = 1'000'000.0;

enum class ErrorKind : uint8_t {
  Disabled,
  InvalidRequest,
  Security,
  Validation,
  UnsupportedArchitecture,
  UnsupportedRuntime,
  Io,
};

inline std::string_view error_code(ErrorKind k) noexcept {
  switch (k) {
  case ErrorKind::Disabled: return "mongrel_kv_disabled";
  case ErrorKind::InvalidRequest: return "invalid_mongrel_kv_request";
  case ErrorKind::Security: return "mongrel_kv_security_error";
  case ErrorKind::Validation: return "invalid_mongrel_kv_page";
  case ErrorKind::UnsupportedArchitecture: return "unsupported_mongrel_kv_architecture";
  case ErrorKind::UnsupportedRuntime: return "unsupported_mongrel_kv_runtime";
  case ErrorKind::Io: return "mongrel_kv_io_error";
  }
  return "invalid_mongrel_kv_request";
}

class Error final : public std::runtime_error {
public:
  Error(ErrorKind k, std::string msg) : std::runtime_error(std::move(msg)), kind_(k) {}
  ErrorKind kind() const noexcept { return kind_; }
  std::string_view code() const noexcept { return error_code(kind_); }

private:
  ErrorKind kind_;
};

inline void secure_zero_bytes(void *ptr, size_t len) noexcept {
  if (!ptr || len == 0u) return;
  auto *p = static_cast<volatile uint8_t *>(ptr);
  for (size_t i = 0; i < len; ++i) p[i] = 0u;
}

template <typename T>
inline void scrub_vector(std::vector<T> &v) noexcept {
  if (!v.empty()) secure_zero_bytes(v.data(), v.size() * sizeof(T));
  v.clear();
  v.shrink_to_fit();
}

inline ErrorKind map_mk_status(mk_status_t st) noexcept {
  switch (st) {
  case MK_ERR_SECURITY:
  case MK_ERR_HMAC_MISMATCH:
  case MK_ERR_DIGEST_MISMATCH:
  case MK_ERR_CRC_MISMATCH:
    return ErrorKind::Security;
  case MK_ERR_IO:
    return ErrorKind::Io;
  case MK_ERR_UNSUPPORTED:
    return ErrorKind::UnsupportedArchitecture;
  default:
    return ErrorKind::Validation;
  }
}

[[noreturn]] inline void throw_mk(mk_status_t st, std::string_view ctx) {
  throw Error(map_mk_status(st), std::string(ctx) + ": " + mk_status_str(st));
}

inline std::string sha256_hex(const uint8_t *data, size_t len) {
  uint8_t dig[MK_SHA256_BYTES];
  mk_sha256(data, len, dig);
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_hex_encode(dig, MK_SHA256_BYTES, hex);
  return std::string(hex, MK_SHA256_HEX_LEN);
}

inline void require_hex64(std::string_view s, std::string_view label) {
  if (s.size() != MK_SHA256_HEX_LEN) {
    throw Error(ErrorKind::Security, std::string(label) + " must be 64 hexadecimal characters");
  }
  uint8_t out[MK_SHA256_BYTES];
  std::string tmp(s);
  if (mk_hex_decode_32(tmp.c_str(), out) != MK_OK) {
    throw Error(ErrorKind::Security, std::string(label) + " must be 64 hexadecimal characters");
  }
}

inline void decode_hex64_or_throw(std::string_view s,
                                  std::string_view label,
                                  uint8_t out[MK_SHA256_BYTES]) {
  require_hex64(s, label);
  std::string tmp(s);
  if (mk_hex_decode_32(tmp.c_str(), out) != MK_OK) {
    throw Error(ErrorKind::Security, std::string(label) + " must be 64 hexadecimal characters");
  }
}

// Delegates directly to canonical <mongrelkv.h> mk_escape_standard_cache_salt (case-sensitive "mongrelkv:").
inline std::string escape_standard_cache_salt(std::string_view salt) {
  if (salt.find('\0') != std::string_view::npos) {
    throw Error(ErrorKind::Security, "standard cache salt must not contain NUL bytes");
  }
  std::string raw(salt);
  size_t need = raw.size() + 32u;
  std::string out(need, '\0');
  size_t out_len = 0u;
  mk_status_t st = mk_escape_standard_cache_salt(raw.c_str(), out.data(), out.size(), &out_len);
  if (st != MK_OK) throw_mk(st, "mk_escape_standard_cache_salt failed");
  out.resize(out_len);
  return out;
}

struct IsolationToken final {
  std::string isolation_key; // "mongrelkv:<64-hex-sha256>"
  uint64_t salt_lo = 0;
  uint64_t salt_hi = 0;
  bool bypass_prefix_cache = true;
  bool skip_spill_tier = true;
  bool skip_agent_context = true;
};

namespace detail {

inline bool contains_nul(std::string_view s) noexcept {
  return s.find('\0') != std::string_view::npos;
}

inline uint64_t read_le_u64(const uint8_t *p) noexcept {
  uint64_t out = 0u;
  for (size_t i = 0; i < 8u; ++i) out |= uint64_t{p[i]} << (i * 8u);
  return out;
}

inline bool valid_env_name(std::string_view name) noexcept {
  if (name.empty()) return false;
  const auto lead = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; };
  const auto cont = [&](unsigned char c) { return lead(c) || (c >= '0' && c <= '9'); };
  if (!lead(static_cast<unsigned char>(name[0]))) return false;
  for (size_t i = 1; i < name.size(); ++i) if (!cont(static_cast<unsigned char>(name[i]))) return false;
  return true;
}

inline std::vector<uint8_t> read_hmac_key_file_strict(const std::string &path) {
  if (path.empty() || contains_nul(path)) {
    throw Error(ErrorKind::Security, "INFERD_MONGREL_KV_HMAC_KEY_FILE must be a non-empty path without NUL");
  }
  const int flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;
  const int fd = ::open(path.c_str(), flags);
  if (fd < 0) {
    const int e = errno;
    if (e == ELOOP || e == EACCES || e == EISDIR || e == ENXIO) {
      throw Error(ErrorKind::Security, "refusing symlink or inaccessible HMAC key file: " + path);
    }
    throw Error(ErrorKind::Io, "failed to open INFERD_MONGREL_KV_HMAC_KEY_FILE: " + path);
  }
  struct stat st{};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw Error(ErrorKind::Io, "failed to fstat INFERD_MONGREL_KV_HMAC_KEY_FILE: " + path);
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    throw Error(ErrorKind::Security, "INFERD_MONGREL_KV_HMAC_KEY_FILE must be a regular file");
  }
  if ((st.st_mode & 077) != 0) {
    ::close(fd);
    throw Error(ErrorKind::Security, "INFERD_MONGREL_KV_HMAC_KEY_FILE must have 0600 (or stricter) permissions");
  }
  if (st.st_size <= 0 || static_cast<size_t>(st.st_size) > kMaxHmacKeyFileBytes) {
    ::close(fd);
    throw Error(ErrorKind::Security, "INFERD_MONGREL_KV_HMAC_KEY_FILE size outside (0, 4096] bytes");
  }
  std::vector<uint8_t> buf;
  buf.reserve(static_cast<size_t>(st.st_size));
  uint8_t chunk[512];
  for (;;) {
    const ssize_t n = ::read(fd, chunk, sizeof(chunk));
    if (n < 0) {
      if (errno == EINTR) continue;
      secure_zero_bytes(chunk, sizeof(chunk));
      scrub_vector(buf);
      ::close(fd);
      throw Error(ErrorKind::Io, "failed to read INFERD_MONGREL_KV_HMAC_KEY_FILE");
    }
    if (n == 0) break;
    if (buf.size() + static_cast<size_t>(n) > kMaxHmacKeyFileBytes) {
      secure_zero_bytes(chunk, sizeof(chunk));
      scrub_vector(buf);
      ::close(fd);
      throw Error(ErrorKind::Security, "INFERD_MONGREL_KV_HMAC_KEY_FILE exceeded 4096 bytes");
    }
    buf.insert(buf.end(), chunk, chunk + n);
  }
  secure_zero_bytes(chunk, sizeof(chunk));
  ::close(fd);
  while (!buf.empty() && (buf.back() == '\n' || buf.back() == '\r')) buf.pop_back();
  if (buf.empty()) {
    throw Error(ErrorKind::Security, "INFERD_MONGREL_KV_HMAC_KEY_FILE is empty");
  }
  return buf;
}

struct ManifestGuard final {
  mk_manifest_t m{};
  bool valid = false;
  ~ManifestGuard() { if (valid) mk_manifest_free(&m); }
  ManifestGuard() = default;
  ManifestGuard(const ManifestGuard &) = delete;
  ManifestGuard &operator=(const ManifestGuard &) = delete;
  ManifestGuard(ManifestGuard &&o) noexcept : m(o.m), valid(o.valid) { o.m = {}; o.valid = false; }
  ManifestGuard &operator=(ManifestGuard &&o) noexcept {
    if (this != &o) {
      if (valid) mk_manifest_free(&m);
      m = o.m;
      valid = o.valid;
      o.m = {};
      o.valid = false;
    }
    return *this;
  }
};

struct BaseFpGuard final {
  mk_base_fingerprint_t fp{};
  bool valid = false;
  ~BaseFpGuard() { if (valid) mk_base_fingerprint_free(&fp); }
  BaseFpGuard() = default;
  BaseFpGuard(const BaseFpGuard &) = delete;
  BaseFpGuard &operator=(const BaseFpGuard &) = delete;
};

} // namespace detail

// Delegates directly to canonical <mongrelkv.h> mk_derive_cache_salt (normative §5 binary transcript).
inline IsolationToken compute_isolation_token(
    const std::optional<std::string> &tenant_id,
    const std::vector<std::string> &page_shas,
    const std::optional<std::string> &sys_sha,
    const std::optional<std::string> &base_fp,
    uint32_t start_pos) {
  auto chk_nul = [](const std::optional<std::string> &s, std::string_view label) {
    if (s && detail::contains_nul(*s)) {
      throw Error(ErrorKind::Security, "isolation salt " + std::string(label) + " must not contain NUL bytes");
    }
  };
  chk_nul(tenant_id, "tenant_id");
  chk_nul(sys_sha, "system_prompt_sha256");
  chk_nul(base_fp, "base_fingerprint");
  std::vector<const char *> sha_ptrs;
  sha_ptrs.reserve(page_shas.size());
  for (const auto &s : page_shas) {
    if (detail::contains_nul(s)) {
      throw Error(ErrorKind::Security, "isolation salt page_sha256 must not contain NUL bytes");
    }
    sha_ptrs.push_back(s.c_str());
  }
  char out_salt[MK_CACHE_SALT_BUF_LEN];
  const mk_status_t st = mk_derive_cache_salt(
      tenant_id ? tenant_id->c_str() : "",
      start_pos,
      sys_sha ? sys_sha->c_str() : nullptr,
      base_fp ? base_fp->c_str() : nullptr,
      sha_ptrs.empty() ? nullptr : sha_ptrs.data(),
      sha_ptrs.size(),
      out_salt);
  if (st != MK_OK) throw_mk(st, "mk_derive_cache_salt failed");

  IsolationToken tok;
  tok.isolation_key = out_salt;
  uint8_t dig[MK_SHA256_BYTES];
  if (tok.isolation_key.size() == 10u + MK_SHA256_HEX_LEN &&
      mk_hex_decode_32(tok.isolation_key.c_str() + 10u, dig) == MK_OK) {
    tok.salt_lo = detail::read_le_u64(dig);
    tok.salt_hi = detail::read_le_u64(dig + 8u);
  }
  return tok;
}

struct Policy final {
  std::vector<std::filesystem::path> allowed_dirs;
  std::optional<std::string> expected_base_fingerprint;
  std::optional<bool> expected_is_oscar_rv_folded;
  std::optional<std::string> expected_system_prompt_sha256;
  std::optional<std::string> expected_model_fingerprint;
  std::optional<std::string> expected_tokenizer_fingerprint;
  std::optional<std::string> expected_adapter_fingerprint;
  std::optional<std::string> expected_prefix_token_sha256;
  std::vector<uint8_t> hmac_key;
  bool require_manifest = false;
  bool require_checksum = false;
  bool require_system_prompt_sha256 = false;
  bool require_base_fingerprint = false;
  bool strict_bolt_geometry = false;
  uint32_t max_pages_per_request = 16u;
  uint32_t max_total_tokens = 1'048'576u;

  ~Policy() { scrub_vector(hmac_key); }
  Policy() = default;
  Policy(const Policy &) = default;
  Policy &operator=(const Policy &) = default;
  Policy(Policy &&) noexcept = default;
  Policy &operator=(Policy &&) noexcept = default;

  bool enabled() const noexcept { return !allowed_dirs.empty(); }
  bool manifest_required() const noexcept {
    return require_manifest || require_checksum || require_system_prompt_sha256 ||
           require_base_fingerprint || !hmac_key.empty() ||
           expected_system_prompt_sha256.has_value() ||
           expected_base_fingerprint.has_value() ||
           expected_is_oscar_rv_folded.has_value();
  }

  // Loads policy settings from inferd's registered knob registry (zero raw getenv calls outside config.h).
  static Policy from_knobs() {
    Policy p;
    if (const char *dirs = knob::raw(KN::INFERD_MONGREL_KV_DIR); dirs && *dirs) {
      std::string s(dirs);
      size_t pos = 0;
      while (pos <= s.size()) {
        size_t colon = s.find(':', pos);
        std::string item = colon == std::string::npos ? s.substr(pos) : s.substr(pos, colon - pos);
        if (!item.empty()) p.allowed_dirs.emplace_back(item);
        if (colon == std::string::npos) break;
        pos = colon + 1u;
      }
    }
    if (const char *fp = knob::raw(KN::INFERD_MONGREL_KV_EXPECTED_BASE_FP); fp && *fp) {
      require_hex64(fp, "INFERD_MONGREL_KV_EXPECTED_BASE_FP");
      p.expected_base_fingerprint = fp;
    }
    if (const char *sys = knob::raw(KN::INFERD_MONGREL_KV_EXPECTED_SYS_SHA); sys && *sys) {
      require_hex64(sys, "INFERD_MONGREL_KV_EXPECTED_SYS_SHA");
      p.expected_system_prompt_sha256 = sys;
    }
    const char *hmac_env = knob::raw(KN::INFERD_MONGREL_KV_HMAC_KEY_ENV);
    const char *hmac_file = knob::raw(KN::INFERD_MONGREL_KV_HMAC_KEY_FILE);
    const bool has_hmac_env = hmac_env && *hmac_env;
    const bool has_hmac_file = hmac_file && *hmac_file;
    if (has_hmac_env && has_hmac_file) {
      throw Error(ErrorKind::InvalidRequest,
                  "INFERD_MONGREL_KV_HMAC_KEY_ENV and INFERD_MONGREL_KV_HMAC_KEY_FILE are mutually exclusive");
    }
    p.require_manifest = knob::on(KN::INFERD_MONGREL_KV_REQUIRE_MANIFEST);
    p.require_checksum = knob::on(KN::INFERD_MONGREL_KV_REQUIRE_CHECKSUM);
    p.require_system_prompt_sha256 = knob::on(KN::INFERD_MONGREL_KV_REQUIRE_SYS_SHA);
    p.require_base_fingerprint = knob::on(KN::INFERD_MONGREL_KV_REQUIRE_BASE_FP);
    p.strict_bolt_geometry = knob::on(KN::INFERD_MONGREL_KV_STRICT_BOLT);
    const bool any_policy = p.manifest_required() || p.strict_bolt_geometry || has_hmac_env || has_hmac_file;
    if (!p.enabled() && any_policy) {
      throw Error(ErrorKind::InvalidRequest,
                  "INFERD_MONGREL_KV_* policy knobs require INFERD_MONGREL_KV_DIR");
    }
    if (has_hmac_env) {
      if (!detail::valid_env_name(hmac_env)) {
        throw Error(ErrorKind::Security,
                    "INFERD_MONGREL_KV_HMAC_KEY_ENV must be a valid POSIX environment variable name");
      }
      const char *secret = knob::secret_env(hmac_env);
      if (!secret || !*secret) {
        throw Error(ErrorKind::Security,
                    std::string("INFERD_MONGREL_KV_HMAC_KEY_ENV variable is unset or empty: ") + hmac_env);
      }
      p.hmac_key.assign(reinterpret_cast<const uint8_t *>(secret),
                        reinterpret_cast<const uint8_t *>(secret) + std::strlen(secret));
    } else if (has_hmac_file) {
      p.hmac_key = detail::read_hmac_key_file_strict(hmac_file);
    }
    return p;
  }

  bool load_model_dir_base_fingerprint(const std::filesystem::path &model_root) {
    std::error_code ec;
    const auto canon = std::filesystem::canonical(model_root, ec);
    if (ec || !std::filesystem::is_directory(canon, ec)) return false;
    uint8_t *raw = nullptr;
    size_t len = 0u;
    const mk_status_t st = mk_read_file_confined(
        canon.string().c_str(), "mindfall_base_fingerprint.json", kMaxManifestBytes, &raw, &len);
    if (st == MK_ERR_IO) {
      mk_free(raw);
      return false;
    }
    if (st != MK_OK) {
      mk_free(raw);
      throw_mk(st, "failed to load mindfall_base_fingerprint.json");
    }
    detail::BaseFpGuard bfg;
    const mk_status_t pst = mk_base_fingerprint_parse(raw, len, /*require_schema=*/1, &bfg.fp);
    mk_free(raw);
    if (pst != MK_OK) throw_mk(pst, "invalid mindfall_base_fingerprint.json");
    bfg.valid = true;
    if (!bfg.fp.has_vo_basis_sha256 || !bfg.fp.vo_basis_sha256.ptr || bfg.fp.vo_basis_sha256.len == 0u) {
      throw Error(ErrorKind::Security, "mindfall_base_fingerprint.json missing vo_basis_sha256");
    }
    const std::string vo(bfg.fp.vo_basis_sha256.ptr, bfg.fp.vo_basis_sha256.len);
    require_hex64(vo, "model mindfall_base_fingerprint.json vo_basis_sha256");
    if (expected_base_fingerprint) {
      require_hex64(*expected_base_fingerprint, "configured expected_base_fingerprint");
      if (!mk_ct_eq_hex32(expected_base_fingerprint->c_str(), vo.c_str())) {
        throw Error(ErrorKind::Security,
                    "configured expected_base_fingerprint disagrees with model mindfall_base_fingerprint.json");
      }
    } else {
      expected_base_fingerprint = vo;
    }
    if (bfg.fp.has_is_oscar_rv_folded) expected_is_oscar_rv_folded = (bfg.fp.is_oscar_rv_folded != 0u);
    return true;
  }
};

struct PageSpec final {
  std::string path;
  std::optional<std::string> manifest_path;
  std::optional<std::string> raw_path;
  std::optional<uint32_t> pos_offset;
  std::optional<uint32_t> expected_crc32;
  std::optional<std::string> expected_sha256;
  std::optional<std::string> expected_system_prompt_sha256;
  std::optional<std::string> expected_base_fingerprint;
  std::optional<std::string> expected_model_fingerprint;
  std::optional<std::string> expected_tokenizer_fingerprint;
  std::optional<std::string> expected_adapter_fingerprint;
  std::optional<std::string> expected_prefix_token_sha256;
  std::optional<std::string> tenant_id;

  template <typename ReqSpecT>
  static PageSpec from_request_spec(const ReqSpecT &src) {
    PageSpec out;
    out.path = src.path;
    if (!src.manifest_path.empty()) out.manifest_path = src.manifest_path;
    if (!src.raw_path.empty()) out.raw_path = src.raw_path;
    if (src.has_pos_offset) out.pos_offset = src.pos_offset;
    if (src.has_expected_crc32) out.expected_crc32 = src.expected_crc32;
    if (!src.expected_sha256.empty()) out.expected_sha256 = src.expected_sha256;
    if (!src.expected_system_prompt_sha256.empty()) out.expected_system_prompt_sha256 = src.expected_system_prompt_sha256;
    if (!src.expected_base_fingerprint.empty()) out.expected_base_fingerprint = src.expected_base_fingerprint;
    if (!src.expected_model_fingerprint.empty()) out.expected_model_fingerprint = src.expected_model_fingerprint;
    if (!src.expected_tokenizer_fingerprint.empty()) out.expected_tokenizer_fingerprint = src.expected_tokenizer_fingerprint;
    if (!src.expected_adapter_fingerprint.empty()) out.expected_adapter_fingerprint = src.expected_adapter_fingerprint;
    if (!src.expected_prefix_token_sha256.empty()) out.expected_prefix_token_sha256 = src.expected_prefix_token_sha256;
    if (!src.tenant_id.empty()) out.tenant_id = src.tenant_id;
    return out;
  }
};

enum class TargetKind : uint8_t {
  HybridSparseAttention, // Gemma-4 / Bolt E4B / Muse Glimmer
  QwenHybrid,            // Qwen4-35B-A3B / Qwen3.8-Flash-Next (non-looped, QSA active)
  Cascade3,              // Cascade 3 (conformance target; unsupported on inferd served models)
  Unsupported,           // Dense Qwen3/3.5/3.6/3.8, looped Qwen4, Inkling, NemoChonk, DeepSeek
};

enum class LayerKind : uint8_t { Global, SlidingWindow, Gdn, Qsa };

struct TargetSpec final {
  TargetKind kind = TargetKind::Unsupported;
  std::string family;
  uint32_t max_context_tokens = 262'144u;
  core::Precision kv_prec = core::Precision::BF16; // BF16 or I8 (KV8); I4 fails closed
  bool state_bf16 = false;                         // STATE_BF16=1 fails closed for MHSP

  uint16_t num_layers = 0;
  uint16_t num_kv_heads = 0;        // global KV heads (or shared KV heads)
  uint16_t local_kv_heads = 0;      // sliding-window KV heads (defaults to num_kv_heads if 0)
  uint16_t global_head_dim = 0;
  uint16_t local_head_dim = 0;
  uint32_t global_rope_dim = 0;
  double global_rope_base = 1'000'000.0;
  mk_rope_style_t rope_style = MK_ROPE_PROPORTIONAL;
  bool has_k_norm_after_rope = false;
  std::vector<LayerKind> layer_kinds;

  uint32_t hidden = 0, n_qsa = 0, n_gdn = 0, idx_hd = 0, idx_kpool = 0, ple_index = 0, hc = 0;
  uint32_t gdn_nk = 0, gdn_nv = 0, gdn_dk = 0, gdn_dv = 0, gdn_dconv = 0, ple_conv_k = 0, ple_ngram = 0;
  int64_t ple_eos_token = 248044;
  uint32_t vocab = 0;

  uint32_t n_mamba = 0, n_attn = 0, n_heads = 0, rope_dim = 0;
  uint32_t ssm_conv_kernel = 0, ssm_inner_size = 0, ssm_n_groups = 0, ssm_state_size = 0, ssm_n_heads = 0,
           ssm_head_dim = 0;
  std::string layer_pattern;

  uint16_t kv_heads_for_layer(bool is_global) const noexcept {
    if (is_global) return num_kv_heads;
    return local_kv_heads ? local_kv_heads : num_kv_heads;
  }

  static TargetSpec bolt_e4b(core::Precision kv_p = core::Precision::BF16) {
    TargetSpec t;
    t.kind = TargetKind::HybridSparseAttention;
    t.family = "Bolt-E4B";
    t.max_context_tokens = 131'072u;
    t.kv_prec = kv_p;
    t.num_layers = 24u;
    t.num_kv_heads = MK_BOLT_N_KV_HEADS;
    t.local_kv_heads = MK_BOLT_N_KV_HEADS;
    t.global_head_dim = MK_BOLT_GLOBAL_HEAD_DIM;
    t.local_head_dim = MK_BOLT_LOCAL_HEAD_DIM;
    t.global_rope_dim = kBoltGlobalRopeDim;
    t.global_rope_base = kBoltGlobalRopeBase;
    t.rope_style = MK_ROPE_PROPORTIONAL;
    t.layer_kinds.resize(24u, LayerKind::SlidingWindow);
    for (uint16_t lid = 0; lid < 24u; ++lid) {
      if (mk_mkkv_is_global_layer(lid)) t.layer_kinds[lid] = LayerKind::Global;
    }
    return t;
  }

  static TargetSpec muse_glimmer(core::Precision kv_p = core::Precision::BF16) {
    TargetSpec t;
    t.kind = TargetKind::HybridSparseAttention;
    t.family = "Muse-Glimmer-1.5-30B";
    t.max_context_tokens = 1'048'576u;
    t.kv_prec = kv_p;
    t.num_layers = 52u;
    t.num_kv_heads = 2u;
    t.local_kv_heads = 2u;
    t.global_head_dim = 128u;
    t.local_head_dim = 128u;
    t.global_rope_dim = 0u;
    t.rope_style = MK_ROPE_NONE;
    t.layer_kinds.resize(52u, LayerKind::SlidingWindow);
    for (uint16_t lid = 0; lid < 52u; ++lid) {
      if (lid % 4u == 3u) t.layer_kinds[lid] = LayerKind::Global;
    }
    return t;
  }

  static TargetSpec qwen4_35b(core::Precision kv_p = core::Precision::BF16, bool st_bf16 = false) {
    TargetSpec t;
    t.kind = TargetKind::QwenHybrid;
    t.family = "Qwen4-35B-A3B";
    t.max_context_tokens = 1'048'576u;
    t.kv_prec = kv_p;
    t.state_bf16 = st_bf16;
    t.hidden = 2048u;
    t.num_layers = 40u;
    t.n_qsa = 10u;
    t.n_gdn = 30u;
    t.num_kv_heads = 2u;
    t.local_kv_heads = 2u;
    t.global_head_dim = 256u;
    t.idx_hd = 128u;
    t.idx_kpool = 4u;
    t.ple_index = 1u;
    t.hc = 4u;
    t.gdn_nk = 16u;
    t.gdn_nv = 32u;
    t.gdn_dk = 128u;
    t.gdn_dv = 128u;
    t.gdn_dconv = 4u;
    t.ple_conv_k = 4u;
    t.ple_ngram = 3u;
    t.vocab = 248320u;
    t.layer_kinds.resize(40u, LayerKind::Gdn);
    for (uint16_t lid = 0; lid < 40u; ++lid) {
      if ((lid + 1u) % 4u == 0u) t.layer_kinds[lid] = LayerKind::Qsa;
    }
    return t;
  }

  // Derives the exact TargetSpec from a checkpoint's config.json (zero substring model-name guessing).
  static TargetSpec from_config_json(const json::Value &root,
                                     bool kv8,
                                     bool kv4,
                                     bool state_bf16,
                                     bool qsa_enabled = true,
                                     bool looped = false,
                                     uint32_t ple_ngram = 3u,
                                     uint32_t max_ctx = 262'144u) {
    const json::Value &c = root.has("text_config") && root["text_config"].type == json::Value::Obj
                               ? root["text_config"]
                               : root;
    const std::string mt = (c.has("model_type") && c["model_type"].type == json::Value::Str)
                               ? c["model_type"].s
                               : std::string();
    const core::Precision kp = kv4 ? core::Precision::I4 : kv8 ? core::Precision::I8 : core::Precision::BF16;

    if (mt.rfind("gemma4", 0) == 0) {
      TargetSpec t;
      t.kind = TargetKind::HybridSparseAttention;
      t.family = mt;
      t.max_context_tokens = max_ctx;
      t.kv_prec = kp;
      t.num_layers = static_cast<uint16_t>(c["num_hidden_layers"].i());
      const int hkv = c["num_key_value_heads"].i();
      const int ghkv = c.has("num_global_key_value_heads") ? c["num_global_key_value_heads"].i() : hkv;
      const int dh = c["head_dim"].i();
      const int gdh = c.has("global_head_dim") ? c["global_head_dim"].i() : dh;
      t.num_kv_heads = static_cast<uint16_t>(ghkv);
      t.local_kv_heads = static_cast<uint16_t>(hkv);
      t.global_head_dim = static_cast<uint16_t>(gdh);
      t.local_head_dim = static_cast<uint16_t>(dh);
      double prf = 1.0;
      double gtheta = 1'000'000.0;
      if (c.has("rope_parameters") && c["rope_parameters"].has("full_attention")) {
        const auto &rf = c["rope_parameters"]["full_attention"];
        if (rf.has("partial_rotary_factor")) prf = rf["partial_rotary_factor"].n;
        if (rf.has("rope_theta")) gtheta = rf["rope_theta"].n;
      }
      t.global_rope_dim = static_cast<uint32_t>(std::llround(static_cast<double>(gdh) * prf));
      t.global_rope_base = gtheta;
      t.rope_style = t.global_rope_dim > 0u ? MK_ROPE_PROPORTIONAL : MK_ROPE_NONE;
      if (!c.has("layer_types") || c["layer_types"].a.size() != t.num_layers) {
        return TargetSpec::unsupported(mt);
      }
      t.layer_kinds.reserve(t.num_layers);
      for (const auto &lt : c["layer_types"].a) {
        t.layer_kinds.push_back(lt.s == "full_attention" ? LayerKind::Global : LayerKind::SlidingWindow);
      }
      return t;
    }

    if (mt.rfind("muse_glimmer", 0) == 0) {
      TargetSpec t;
      t.kind = TargetKind::HybridSparseAttention;
      t.family = mt;
      t.max_context_tokens = max_ctx;
      t.kv_prec = kp;
      t.num_layers = static_cast<uint16_t>(c["num_hidden_layers"].i());
      const int hkv = c["num_key_value_heads"].i();
      const int dh = c["head_dim"].i();
      t.num_kv_heads = static_cast<uint16_t>(hkv);
      t.local_kv_heads = static_cast<uint16_t>(hkv);
      t.global_head_dim = static_cast<uint16_t>(dh);
      t.local_head_dim = static_cast<uint16_t>(dh);
      t.global_rope_dim = 0u;
      t.rope_style = MK_ROPE_NONE;
      if (!c.has("layer_types") || c["layer_types"].a.size() != t.num_layers) {
        return TargetSpec::unsupported(mt);
      }
      t.layer_kinds.reserve(t.num_layers);
      for (const auto &lt : c["layer_types"].a) {
        t.layer_kinds.push_back(lt.s == "full_attention" ? LayerKind::Global : LayerKind::SlidingWindow);
      }
      return t;
    }

    if ((mt.rfind("qwen4_exp", 0) == 0 || mt.rfind("qwen4_moe", 0) == 0) && !looped && qsa_enabled &&
        c.has("indexer_head_dim") && c["indexer_head_dim"].i() > 0) {
      TargetSpec t;
      t.kind = TargetKind::QwenHybrid;
      t.family = mt;
      t.max_context_tokens = max_ctx;
      t.kv_prec = kp;
      t.state_bf16 = state_bf16;
      t.hidden = static_cast<uint32_t>(c["hidden_size"].i());
      t.num_layers = static_cast<uint16_t>(c["num_hidden_layers"].i());
      t.num_kv_heads = static_cast<uint16_t>(c["num_key_value_heads"].i());
      t.local_kv_heads = t.num_kv_heads;
      t.global_head_dim = static_cast<uint16_t>(c["head_dim"].i());
      t.idx_hd = static_cast<uint32_t>(c["indexer_head_dim"].i());
      t.idx_kpool = static_cast<uint32_t>(c.has("indexer_compress_ratio") ? c["indexer_compress_ratio"].i() : 4);
      t.hc = static_cast<uint32_t>(c.has("hc_count") ? c["hc_count"].i() : 4);
      t.ple_index = (c.has("ple_layer_ids") && !c["ple_layer_ids"].a.empty())
                        ? static_cast<uint32_t>(c["ple_layer_ids"].a[0].i() - 1)
                        : 0u;
      t.gdn_nk = static_cast<uint32_t>(c["linear_num_key_heads"].i());
      t.gdn_nv = static_cast<uint32_t>(c["linear_num_value_heads"].i());
      t.gdn_dk = static_cast<uint32_t>(c["linear_key_head_dim"].i());
      t.gdn_dv = static_cast<uint32_t>(c["linear_value_head_dim"].i());
      t.gdn_dconv = static_cast<uint32_t>(c["linear_conv_kernel_dim"].i());
      t.ple_conv_k = 4u;
      t.ple_ngram = ple_ngram;
      t.vocab = static_cast<uint32_t>(c["vocab_size"].i());
      const int interval = c.has("full_attention_interval") ? c["full_attention_interval"].i() : 4;
      t.layer_kinds.reserve(t.num_layers);
      for (uint16_t lid = 0; lid < t.num_layers; ++lid) {
        const bool is_qsa = (c.has("layer_types") && c["layer_types"].a.size() == t.num_layers)
                                ? (c["layer_types"].a[lid].s != "linear_attention")
                                : (interval > 0 && ((lid + 1) % interval == 0));
        t.layer_kinds.push_back(is_qsa ? LayerKind::Qsa : LayerKind::Gdn);
        if (is_qsa) ++t.n_qsa;
        else ++t.n_gdn;
      }
      return t;
    }

    return TargetSpec::unsupported(mt.empty() ? "unknown" : mt);
  }

  // Template bridge accepting Qwen35Config directly (zero Metal header coupling in inferd_mongrelkv.h).
  template <typename QwenCfgT>
  static TargetSpec from_qwen35_config(const QwenCfgT &cfg,
                                       bool kv8,
                                       bool kv4,
                                       bool state_bf16,
                                       uint32_t ple_ngram = 3u,
                                       uint32_t max_ctx = 262'144u) {
    const core::Precision kp = kv4 ? core::Precision::I4 : kv8 ? core::Precision::I8 : core::Precision::BF16;
    if (cfg.gemma) {
      TargetSpec t;
      t.kind = TargetKind::HybridSparseAttention;
      t.family = "gemma4";
      t.max_context_tokens = max_ctx;
      t.kv_prec = kp;
      t.num_layers = static_cast<uint16_t>(cfg.layers);
      t.num_kv_heads = static_cast<uint16_t>(cfg.ghkv);
      t.local_kv_heads = static_cast<uint16_t>(cfg.hkv);
      t.global_head_dim = static_cast<uint16_t>(cfg.gdh);
      t.local_head_dim = static_cast<uint16_t>(cfg.dh);
      t.global_rope_dim = static_cast<uint32_t>(cfg.grot);
      t.global_rope_base = static_cast<double>(cfg.gtheta);
      t.rope_style = t.global_rope_dim > 0u ? MK_ROPE_PROPORTIONAL : MK_ROPE_NONE;
      t.layer_kinds.resize(t.num_layers, LayerKind::SlidingWindow);
      for (uint16_t lid = 0; lid < t.num_layers; ++lid) {
        if (cfg.global(lid)) t.layer_kinds[lid] = LayerKind::Global;
      }
      return t;
    }
    if (cfg.glimmer) {
      TargetSpec t;
      t.kind = TargetKind::HybridSparseAttention;
      t.family = "muse_glimmer";
      t.max_context_tokens = max_ctx;
      t.kv_prec = kp;
      t.num_layers = static_cast<uint16_t>(cfg.layers);
      t.num_kv_heads = static_cast<uint16_t>(cfg.hkv);
      t.local_kv_heads = static_cast<uint16_t>(cfg.hkv);
      t.global_head_dim = static_cast<uint16_t>(cfg.dh);
      t.local_head_dim = static_cast<uint16_t>(cfg.dh);
      t.global_rope_dim = 0u;
      t.rope_style = MK_ROPE_NONE;
      t.layer_kinds.resize(t.num_layers, LayerKind::SlidingWindow);
      for (uint16_t lid = 0; lid < t.num_layers; ++lid) {
        if (cfg.global(lid)) t.layer_kinds[lid] = LayerKind::Global;
      }
      return t;
    }
    if (cfg.qwen4 && cfg.qsa && cfg.loop_T == 1) {
      TargetSpec t;
      t.kind = TargetKind::QwenHybrid;
      t.family = "qwen4";
      t.max_context_tokens = max_ctx;
      t.kv_prec = kp;
      t.state_bf16 = state_bf16;
      t.hidden = static_cast<uint32_t>(cfg.hidden);
      t.num_layers = static_cast<uint16_t>(cfg.layers);
      t.num_kv_heads = static_cast<uint16_t>(cfg.hkv);
      t.local_kv_heads = static_cast<uint16_t>(cfg.hkv);
      t.global_head_dim = static_cast<uint16_t>(cfg.dh);
      t.idx_hd = static_cast<uint32_t>(cfg.qsa_dim);
      t.idx_kpool = static_cast<uint32_t>(cfg.qsa_ratio);
      t.ple_index = cfg.ple_ids.empty() ? 0u : static_cast<uint32_t>(cfg.ple_ids[0]);
      t.hc = static_cast<uint32_t>(cfg.hc);
      t.gdn_nk = static_cast<uint32_t>(cfg.lhk);
      t.gdn_nv = static_cast<uint32_t>(cfg.lhv);
      t.gdn_dk = static_cast<uint32_t>(cfg.ldk);
      t.gdn_dv = static_cast<uint32_t>(cfg.ldv);
      t.gdn_dconv = static_cast<uint32_t>(cfg.conv_k);
      t.ple_conv_k = 4u;
      t.ple_ngram = ple_ngram;
      t.vocab = static_cast<uint32_t>(cfg.vocab);
      t.layer_kinds.resize(t.num_layers, LayerKind::Gdn);
      for (uint16_t lid = 0; lid < t.num_layers; ++lid) {
        if (!cfg.is_linear(lid)) {
          t.layer_kinds[lid] = LayerKind::Qsa;
          ++t.n_qsa;
        } else {
          ++t.n_gdn;
        }
      }
      return t;
    }
    return TargetSpec::unsupported(cfg.family());
  }

  static TargetSpec from_mhsp_page(const mk_mhsp_page_t &p,
                                   core::Precision kv_p = core::Precision::BF16,
                                   bool st_bf16 = false) {
    TargetSpec t;
    t.kind = TargetKind::QwenHybrid;
    t.family = "Qwen4-Custom";
    t.kv_prec = kv_p;
    t.state_bf16 = st_bf16;
    t.max_context_tokens = std::max(p.envelope.tmax, p.envelope.n_pos);
    t.hidden = p.header.hidden;
    t.num_layers = static_cast<uint16_t>(p.header.n_layers);
    t.n_qsa = p.header.n_qsa;
    t.n_gdn = p.header.n_gdn;
    t.num_kv_heads = static_cast<uint16_t>(p.header.n_kv_heads);
    t.local_kv_heads = t.num_kv_heads;
    t.global_head_dim = static_cast<uint16_t>(p.header.head_dim);
    t.idx_hd = p.header.idx_hd;
    t.idx_kpool = p.header.idx_kpool;
    t.ple_index = p.header.ple_index;
    t.hc = p.header.hc;
    t.gdn_nk = p.header.gdn_nk;
    t.gdn_nv = p.header.gdn_nv;
    t.gdn_dk = p.header.gdn_dk;
    t.gdn_dv = p.header.gdn_dv;
    t.gdn_dconv = p.header.gdn_dconv;
    t.ple_conv_k = p.header.ple_conv_k;
    t.ple_ngram = p.header.ple_ngram;
    t.vocab = p.header.vocab;
    t.layer_kinds.assign(p.header.n_layers, LayerKind::Gdn);
    for (size_t i = 0; i < p.n_layer_rows; ++i) {
      if (p.layers[i].row.layer_type == MK_MHSP_LAYER_TYPE_QSA &&
          p.layers[i].row.layer_id < t.layer_kinds.size()) {
        t.layer_kinds[p.layers[i].row.layer_id] = LayerKind::Qsa;
      }
    }
    return t;
  }

  static TargetSpec from_chsp_page(const mk_chsp_page_t &p,
                                   core::Precision kv_p = core::Precision::BF16) {
    TargetSpec t;
    t.kind = TargetKind::Cascade3;
    t.family = "Cascade-3";
    t.kv_prec = kv_p;
    t.max_context_tokens = std::max(p.envelope.tmax, p.envelope.n_pos);
    t.hidden = p.header.hidden;
    t.n_mamba = p.header.n_mamba;
    t.n_attn = p.header.n_attn;
    t.n_heads = p.header.n_heads;
    t.num_kv_heads = static_cast<uint16_t>(p.header.n_kv_heads);
    t.local_kv_heads = t.num_kv_heads;
    t.global_head_dim = static_cast<uint16_t>(p.header.head_dim);
    t.rope_dim = p.header.rope_dim;
    t.ssm_conv_kernel = p.header.ssm_conv_kernel;
    t.ssm_inner_size = p.header.ssm_inner_size;
    t.ssm_n_groups = p.header.ssm_n_groups;
    t.ssm_state_size = p.header.ssm_state_size;
    t.ssm_n_heads = p.header.ssm_n_heads;
    t.ssm_head_dim = p.header.ssm_head_dim;
    t.layer_pattern.assign(reinterpret_cast<const char *>(p.header.layer_pattern),
                           p.header.layer_pattern_len);
    return t;
  }

  static TargetSpec unsupported(std::string fam) {
    TargetSpec t;
    t.kind = TargetKind::Unsupported;
    t.family = std::move(fam);
    return t;
  }
};

struct SparseMkkvLayer final {
  uint16_t layer_id = 0;
  uint16_t head_dim = 0;
  bool is_global = false;
  std::vector<float> k_htd; // [n_kv_heads, total_tokens, head_dim]
  std::vector<float> v_htd;
};

struct SparseMkkvHydration final {
  mk_mkkv_scope_t scope = MK_SCOPE_FA_5_11_17_23;
  uint16_t n_kv_heads = 0;
  uint32_t start_pos = 0;
  uint32_t total_tokens = 0;
  std::vector<SparseMkkvLayer> layers;
  std::vector<uint16_t> unpopulated_swa_layers;
  IsolationToken isolation;

  void scrub() noexcept {
    for (auto &l : layers) { scrub_vector(l.k_htd); scrub_vector(l.v_htd); }
    layers.clear();
    total_tokens = 0u;
  }
  ~SparseMkkvHydration() { scrub(); }
  SparseMkkvHydration() = default;
  SparseMkkvHydration(const SparseMkkvHydration &) = default;
  SparseMkkvHydration &operator=(const SparseMkkvHydration &) = default;
  SparseMkkvHydration(SparseMkkvHydration &&) noexcept = default;
  SparseMkkvHydration &operator=(SparseMkkvHydration &&) noexcept = default;
};

struct Qwen4QsaLayer final {
  uint16_t layer_id = 0;
  bool is_mtp = false;
  std::vector<float> k_htd, v_htd;
  std::vector<float> raw_index_tail;
  uint32_t raw_index_tail_len = 0;
  std::vector<float> pooled_index_keys;
  uint32_t pool_stride = 0, n_pool = 0;
};

struct Qwen4GdnLayer final {
  uint16_t layer_id = 0;
  std::vector<float> conv_state, recurrent_state;
};

struct Qwen4MhspHydration final {
  uint16_t version = 0;
  mk_hybrid_recurrent_quant_t recurrent_quant = MK_RECURRENT_FP32;
  uint32_t n_pos = 0, tmax = 0, n_kv_heads = 0, head_dim = 0, idx_hd = 0, ple_ngram = 0;
  std::vector<Qwen4QsaLayer> qsa_layers;
  std::vector<Qwen4GdnLayer> gdn_layers;
  std::vector<float> ple_conv, last_h_nextn;
  std::vector<int32_t> tok_hist;
  std::vector<int64_t> ple_token_history;
  IsolationToken isolation;

  void scrub() noexcept {
    for (auto &q : qsa_layers) {
      scrub_vector(q.k_htd); scrub_vector(q.v_htd);
      scrub_vector(q.raw_index_tail); scrub_vector(q.pooled_index_keys);
    }
    qsa_layers.clear();
    for (auto &g : gdn_layers) { scrub_vector(g.conv_state); scrub_vector(g.recurrent_state); }
    gdn_layers.clear();
    scrub_vector(ple_conv); scrub_vector(tok_hist); scrub_vector(ple_token_history); scrub_vector(last_h_nextn);
    n_pos = 0u;
  }
  ~Qwen4MhspHydration() { scrub(); }
  Qwen4MhspHydration() = default;
  Qwen4MhspHydration(const Qwen4MhspHydration &) = default;
  Qwen4MhspHydration &operator=(const Qwen4MhspHydration &) = default;
  Qwen4MhspHydration(Qwen4MhspHydration &&) noexcept = default;
  Qwen4MhspHydration &operator=(Qwen4MhspHydration &&) noexcept = default;
};

struct CascadeMambaLayer final {
  size_t mamba_idx = 0;
  std::vector<float> conv_state, ssm_state;
};

struct CascadeAttnLayer final {
  size_t attn_idx = 0;
  std::vector<float> k_htd, v_htd;
};

struct CascadeChspHydration final {
  uint16_t version = 0;
  mk_hybrid_recurrent_quant_t recurrent_quant = MK_RECURRENT_FP32;
  uint32_t n_pos = 0, tmax = 0, n_kv_heads = 0, head_dim = 0, rope_dim = 0;
  std::vector<CascadeMambaLayer> mamba_layers;
  std::vector<CascadeAttnLayer> attn_layers;
  std::vector<float> last_hidden;
  IsolationToken isolation;

  void scrub() noexcept {
    for (auto &m : mamba_layers) { scrub_vector(m.conv_state); scrub_vector(m.ssm_state); }
    mamba_layers.clear();
    for (auto &a : attn_layers) { scrub_vector(a.k_htd); scrub_vector(a.v_htd); }
    attn_layers.clear();
    scrub_vector(last_hidden);
    n_pos = 0u;
  }
  ~CascadeChspHydration() { scrub(); }
  CascadeChspHydration() = default;
  CascadeChspHydration(const CascadeChspHydration &) = default;
  CascadeChspHydration &operator=(const CascadeChspHydration &) = default;
  CascadeChspHydration(CascadeChspHydration &&) noexcept = default;
  CascadeChspHydration &operator=(CascadeChspHydration &&) noexcept = default;
};

using HydratedPrefix = std::variant<SparseMkkvHydration, Qwen4MhspHydration, CascadeChspHydration>;

inline std::vector<float> extract_mhsp_raw_index_tail(
    const float *ring, size_t ring_len, uint32_t n_pos, uint32_t stride, uint32_t idx_hd) {
  const size_t expected = MK_MHSP_INDEXER_RING_ENTRIES * size_t{idx_hd};
  if (ring_len != expected) {
    throw Error(ErrorKind::Validation, "MHSP indexer ring length disagrees with 64 * idx_hd");
  }
  const uint32_t eff = std::max(stride, uint32_t{1});
  const uint32_t rem = n_pos % eff;
  std::vector<float> tail(size_t{rem} * idx_hd, 0.0f);
  const uint32_t base = n_pos - rem;
  for (uint32_t m = 0; m < rem; ++m) {
    const size_t slot = (base + m) & (MK_MHSP_INDEXER_RING_ENTRIES - 1u);
    std::memcpy(tail.data() + size_t{m} * idx_hd, ring + slot * idx_hd, size_t{idx_hd} * sizeof(float));
  }
  return tail;
}

inline std::vector<int64_t> trailing_ple_token_history(
    const int32_t *tok_hist, size_t len, uint32_t ngram_size, int64_t eos_token_id) {
  const size_t ctx = ngram_size > 0u ? size_t{ngram_size - 1u} : 0u;
  if (ctx == 0u) return {};
  if (len >= ctx) {
    std::vector<int64_t> out(ctx);
    const size_t start = len - ctx;
    for (size_t i = 0; i < ctx; ++i) out[i] = tok_hist[start + i];
    return out;
  }
  std::vector<int64_t> out(ctx, eos_token_id);
  const size_t pad = ctx - len;
  for (size_t i = 0; i < len; ++i) out[pad + i] = tok_hist[i];
  return out;
}

inline std::vector<uint16_t> narrow_f32_checked(const float *vals, size_t n, bool to_fp16) {
  std::vector<uint16_t> out;
  out.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    uint16_t bits = 0u;
    const mk_status_t st = to_fp16 ? mk_f32_to_f16_finite(vals[i], &bits) : mk_f32_to_bf16_finite(vals[i], &bits);
    if (st != MK_OK) throw_mk(st, "non-finite or overflowing activation narrowing");
    out.push_back(bits);
  }
  return out;
}

namespace detail {

struct ConfinedRead final {
  std::vector<uint8_t> bytes;
  std::filesystem::path root;
  std::string rel;
};

inline ConfinedRead read_confined_multi(
    const std::vector<std::filesystem::path> &dirs,
    const std::string &rel,
    size_t max_bytes,
    bool optional_missing,
    bool *found = nullptr) {
  if (found) *found = false;
  if (rel.empty() || contains_nul(rel)) {
    throw Error(ErrorKind::Security, "MongrelKV path must be non-empty without NUL bytes");
  }
  mk_status_t last_st = MK_ERR_IO;
  for (const auto &dir : dirs) {
    std::error_code ec;
    const auto canon = std::filesystem::canonical(dir, ec);
    if (ec || !std::filesystem::is_directory(canon, ec)) continue;
    uint8_t *raw = nullptr;
    size_t len = 0u;
    const mk_status_t st = mk_read_file_confined(canon.string().c_str(), rel.c_str(), max_bytes, &raw, &len);
    if (st == MK_OK) {
      ConfinedRead r;
      r.bytes.assign(raw, raw + len);
      r.root = canon;
      r.rel = rel;
      mk_free(raw);
      if (found) *found = true;
      return r;
    }
    mk_free(raw);
    if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT) {
      throw_mk(st, "confined MongrelKV file read rejected");
    }
    last_st = st;
  }
  if (optional_missing && last_st == MK_ERR_IO) return {};
  throw Error(ErrorKind::Security, "MongrelKV file not accessible inside allowed directories: " + rel);
}

struct Bundle final {
  std::vector<uint8_t> blob;
  std::string blob_sha256;
  std::optional<std::vector<uint8_t>> manifest_bytes;
  std::optional<std::vector<uint8_t>> raw_sidecar;
  ManifestGuard manifest;
};

inline Bundle load_bundle(const Policy &policy, const PageSpec &spec) {
  auto page = read_confined_multi(policy.allowed_dirs, spec.path, MK_MAX_PAGE_BYTES, false);
  Bundle b;
  b.blob_sha256 = sha256_hex(page.bytes.data(), page.bytes.size());
  b.blob = std::move(page.bytes);
  const std::vector<std::filesystem::path> single{page.root};

  if (spec.manifest_path) {
    auto m = read_confined_multi(policy.allowed_dirs, *spec.manifest_path, kMaxManifestBytes, false);
    b.manifest_bytes = std::move(m.bytes);
  } else {
    const std::string c1 = page.rel + ".manifest.json";
    std::filesystem::path alt(page.rel);
    alt.replace_extension(".manifest.json");
    for (const auto &cand : {c1, alt.string()}) {
      bool ok = false;
      auto m = read_confined_multi(single, cand, kMaxManifestBytes, true, &ok);
      if (ok) {
        b.manifest_bytes = std::move(m.bytes);
        break;
      }
    }
  }
  if (spec.raw_path) {
    auto r = read_confined_multi(policy.allowed_dirs, *spec.raw_path, MK_MAX_PAGE_BYTES, false);
    b.raw_sidecar = std::move(r.bytes);
  } else if (b.manifest_bytes) {
    const std::string r1 = page.rel + ".raw";
    std::filesystem::path alt(page.rel);
    alt.replace_extension(".raw");
    for (const auto &cand : {r1, alt.string()}) {
      bool ok = false;
      auto r = read_confined_multi(single, cand, MK_MAX_PAGE_BYTES, true, &ok);
      if (ok) {
        b.raw_sidecar = std::move(r.bytes);
        break;
      }
    }
  }
  return b;
}

inline std::optional<std::string> mk_str_opt(const mk_str_t &s) {
  if (!s.ptr || s.len == 0u) return std::nullopt;
  return std::string(s.ptr, s.len);
}

// Delegates 100% of manifest parsing, canonical HMAC signing, .raw binding, system_prompt_sha256,
// and base_fingerprint checks to canonical <mongrelkv.h> mk_verify_manifest_bundle.
inline void verify_bundle_security(
    const Policy &policy,
    const PageSpec &spec,
    Bundle &b,
    bool is_hybrid,
    const std::optional<std::string> &req_sys_sha) {
  if (spec.expected_system_prompt_sha256) {
    require_hex64(*spec.expected_system_prompt_sha256, "request expected_system_prompt_sha256");
    if (req_sys_sha &&
        !mk_ct_eq_hex32(spec.expected_system_prompt_sha256->c_str(), req_sys_sha->c_str())) {
      throw Error(ErrorKind::Security, "request expected_system_prompt_sha256 disagrees with system prompt");
    }
  }
  if (policy.expected_system_prompt_sha256) {
    require_hex64(*policy.expected_system_prompt_sha256, "server expected_system_prompt_sha256");
  }
  if (policy.expected_base_fingerprint) {
    require_hex64(*policy.expected_base_fingerprint, "server expected_base_fingerprint");
  }
  if (spec.expected_base_fingerprint) {
    require_hex64(*spec.expected_base_fingerprint, "request expected_base_fingerprint");
  }
  if (spec.expected_sha256) require_hex64(*spec.expected_sha256, "expected_sha256");

  const bool need_manifest = policy.manifest_required() ||
                             spec.expected_system_prompt_sha256.has_value() ||
                             spec.expected_base_fingerprint.has_value();
  mk_bundle_policy_t bp{};
  if (spec.expected_crc32) {
    bp.check_crc32 = 1;
    bp.expected_crc32 = *spec.expected_crc32;
  }
  if (spec.expected_sha256) bp.expected_page_sha256 = spec.expected_sha256->c_str();
  if (!policy.hmac_key.empty()) {
    bp.hmac_key = policy.hmac_key.data();
    bp.hmac_key_len = policy.hmac_key.size();
  }
  bp.require_manifest = need_manifest ? 1 : 0;
  bp.require_checksum = policy.require_checksum ? 1 : 0;
  bp.require_system_prompt_sha256 = policy.require_system_prompt_sha256 ? 1 : 0;
  if (policy.expected_system_prompt_sha256) {
    bp.expected_system_prompt_sha256 = policy.expected_system_prompt_sha256->c_str();
  } else if (spec.expected_system_prompt_sha256) {
    bp.expected_system_prompt_sha256 = spec.expected_system_prompt_sha256->c_str();
  }
  bp.require_base_fingerprint = policy.require_base_fingerprint ? 1 : 0;
  if (policy.expected_base_fingerprint) {
    bp.expected_vo_basis_sha256 = policy.expected_base_fingerprint->c_str();
  } else if (spec.expected_base_fingerprint) {
    bp.expected_vo_basis_sha256 = spec.expected_base_fingerprint->c_str();
  }
  if (policy.expected_is_oscar_rv_folded) {
    bp.check_is_oscar_rv_folded = 1;
    bp.expected_is_oscar_rv_folded = *policy.expected_is_oscar_rv_folded ? 1 : 0;
  }
  if (b.manifest_bytes) {
    bp.check_valid_ts = 1;
    bp.current_unix_ts = static_cast<int64_t>(std::time(nullptr));
  }
  bp.is_hybrid_page = is_hybrid ? 1 : 0;

  mk_manifest_t parsed{};
  const mk_status_t st = mk_verify_manifest_bundle(
      b.blob.data(), b.blob.size(),
      b.manifest_bytes ? b.manifest_bytes->data() : nullptr,
      b.manifest_bytes ? b.manifest_bytes->size() : 0u,
      b.raw_sidecar ? b.raw_sidecar->data() : nullptr,
      b.raw_sidecar ? b.raw_sidecar->size() : 0u,
      b.raw_sidecar ? 1 : 0,
      &bp,
      b.manifest_bytes ? &parsed : nullptr);
  if (st != MK_OK) throw_mk(st, "manifest/bundle security verification failed");
  if (b.manifest_bytes) {
    b.manifest.m = parsed;
    b.manifest.valid = true;
    const auto &m = b.manifest.m;
    // Also cross-check request-level overrides when both server and request specify expectations.
    if (m.has_system_prompt_sha256) {
      const auto msys = mk_str_opt(m.system_prompt_sha256);
      if (msys) {
        require_hex64(*msys, "manifest system_prompt_sha256");
        if (spec.expected_system_prompt_sha256 &&
            !mk_ct_eq_hex32(msys->c_str(), spec.expected_system_prompt_sha256->c_str())) {
          throw Error(ErrorKind::Security, "request expected_system_prompt_sha256 disagrees with manifest");
        }
        if (req_sys_sha && !mk_ct_eq_hex32(msys->c_str(), req_sys_sha->c_str())) {
          throw Error(ErrorKind::Security, "effective request system_prompt_sha256 disagrees with manifest");
        }
      }
    }
    if (spec.expected_base_fingerprint) {
      if (!m.has_base_fingerprint || !m.base_fingerprint.has_vo_basis_sha256) {
        throw Error(ErrorKind::Security, "manifest missing base_fingerprint.vo_basis_sha256");
      }
      const auto mvo = mk_str_opt(m.base_fingerprint.vo_basis_sha256);
      if (!mvo || !mk_ct_eq_hex32(mvo->c_str(), spec.expected_base_fingerprint->c_str())) {
        throw Error(ErrorKind::Security, "request expected_base_fingerprint disagrees with manifest");
      }
    }
  }
}

inline void verify_hybrid_manifest_and_envelope(
    const Policy &policy,
    const PageSpec &spec,
    const Bundle &b,
    const mk_hybrid_envelope_t &env) {
  if (b.manifest.valid && b.manifest.m.has_captured_token_origin && b.manifest.m.captured_token_origin != 0u) {
    throw Error(ErrorKind::Security, "hybrid manifest captured_token_origin must be 0 or absent");
  }
  auto check_dig = [](const uint8_t actual[MK_FINGERPRINT_BYTES],
                      const std::optional<std::string> &expected,
                      std::string_view label) {
    if (!expected) return;
    uint8_t want[MK_SHA256_BYTES];
    decode_hex64_or_throw(*expected, label, want);
    if (!mk_ct_eq(actual, want, MK_SHA256_BYTES)) {
      throw Error(ErrorKind::Security, "hybrid envelope " + std::string(label) + " mismatch");
    }
  };
  check_dig(env.model_fingerprint, policy.expected_model_fingerprint, "model_fingerprint");
  check_dig(env.model_fingerprint, spec.expected_model_fingerprint, "request model_fingerprint");
  check_dig(env.tokenizer_fingerprint, policy.expected_tokenizer_fingerprint, "tokenizer_fingerprint");
  check_dig(env.tokenizer_fingerprint, spec.expected_tokenizer_fingerprint, "request tokenizer_fingerprint");
  check_dig(env.adapter_fingerprint, policy.expected_adapter_fingerprint, "adapter_fingerprint");
  check_dig(env.adapter_fingerprint, spec.expected_adapter_fingerprint, "request adapter_fingerprint");
  check_dig(env.prefix_token_sha256, policy.expected_prefix_token_sha256, "prefix_token_sha256");
  check_dig(env.prefix_token_sha256, spec.expected_prefix_token_sha256, "request prefix_token_sha256");
  if (b.manifest.valid && b.manifest.m.has_prefix_token_sha256) {
    if (auto mp = mk_str_opt(b.manifest.m.prefix_token_sha256)) {
      check_dig(env.prefix_token_sha256, mp, "manifest prefix_token_sha256");
    }
  }
}

inline void validate_mhsp_internal(const mk_mhsp_page_t &page) {
  for (size_t i = 0; i < page.n_layer_rows; ++i) {
    const auto &row = page.layers[i].row;
    if (row.layer_type == MK_MHSP_LAYER_TYPE_MTP && (row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
      throw Error(ErrorKind::Validation, "MHSP MTP layer row must not carry PRESENCE_INDEXER");
    }
    if (row.layer_type == MK_MHSP_LAYER_TYPE_QSA && (row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u &&
        row.pool_stride > 64u) {
      throw Error(ErrorKind::Validation, "MHSP QSA indexer pool_stride exceeds 64");
    }
  }
  if (page.envelope.n_pos > 0u) {
    if (!page.tok_hist || page.tok_hist_len != page.envelope.n_pos) {
      throw Error(ErrorKind::Validation, "MHSP tok_hist length disagrees with envelope n_pos");
    }
    mk_sha256_ctx_t ctx;
    mk_sha256_init(&ctx);
    for (size_t i = 0; i < page.tok_hist_len; ++i) {
      if (page.tok_hist[i] < 0 ||
          (page.header.vocab > 0u && static_cast<uint64_t>(page.tok_hist[i]) >= page.header.vocab)) {
        throw Error(ErrorKind::Validation, "MHSP tok_hist token id out of [0, vocab) bounds");
      }
      const uint32_t u = static_cast<uint32_t>(page.tok_hist[i]);
      const uint8_t le[4] = {
          static_cast<uint8_t>(u & 0xFFu), static_cast<uint8_t>((u >> 8u) & 0xFFu),
          static_cast<uint8_t>((u >> 16u) & 0xFFu), static_cast<uint8_t>((u >> 24u) & 0xFFu),
      };
      mk_sha256_update(&ctx, le, sizeof(le));
    }
    uint8_t dig[MK_SHA256_BYTES];
    mk_sha256_final(&ctx, dig);
    if (!mk_ct_eq(dig, page.envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
      throw Error(ErrorKind::Security, "MHSP prefix_token_sha256 disagrees with SHA256(le32(tok_hist))");
    }
  }
}

inline void transpose_thd_to_htd(
    const float *src, float *dst, size_t src_t, size_t dst_total_t, size_t dst_t_off, size_t n_kv, size_t hd) noexcept {
  for (size_t t = 0; t < src_t; ++t) {
    for (size_t h = 0; h < n_kv; ++h) {
      std::memcpy(dst + (h * dst_total_t + (dst_t_off + t)) * hd,
                  src + (t * n_kv + h) * hd, hd * sizeof(float));
    }
  }
}

inline void check_kv_prec(core::Precision p) {
  if (p != core::Precision::BF16 && p != core::Precision::I8) {
    throw Error(ErrorKind::UnsupportedRuntime,
                "MongrelKV injection requires BF16 or 8-bit (KV8) paged KV; KV4 fails closed");
  }
}

struct MkkvGuard final {
  mk_mkkv_page_t page{};
  ~MkkvGuard() { mk_mkkv_page_free(&page); }
  MkkvGuard() = default;
  MkkvGuard(const MkkvGuard &) = delete;
  MkkvGuard &operator=(const MkkvGuard &) = delete;
  MkkvGuard(MkkvGuard &&o) noexcept : page(o.page) { o.page = {}; }
};
struct MhspGuard final {
  mk_mhsp_page_t page{};
  ~MhspGuard() { mk_mhsp_page_free(&page); }
  MhspGuard() = default;
  MhspGuard(const MhspGuard &) = delete;
  MhspGuard &operator=(const MhspGuard &) = delete;
};
struct ChspGuard final {
  mk_chsp_page_t page{};
  ~ChspGuard() { mk_chsp_page_free(&page); }
  ChspGuard() = default;
  ChspGuard(const ChspGuard &) = delete;
  ChspGuard &operator=(const ChspGuard &) = delete;
};

} // namespace detail

inline HydratedPrefix load_and_hydrate(
    const Policy &policy,
    const TargetSpec &target,
    const std::vector<PageSpec> &specs,
    const std::optional<std::string> &req_sys_sha = std::nullopt) {
  if (!policy.enabled()) {
    throw Error(ErrorKind::Disabled, "MongrelKV page loading is disabled; set INFERD_MONGREL_KV_DIR");
  }
  if (specs.empty() || specs.size() > policy.max_pages_per_request) {
    throw Error(ErrorKind::InvalidRequest, "MongrelKV page count outside [1, max_pages_per_request]");
  }
  auto first = detail::load_bundle(policy, specs[0]);
  const mk_format_t fmt = mk_detect_format(first.blob.data(), first.blob.size());

  if (fmt == MK_FORMAT_MKKV) {
    if (target.kind != TargetKind::HybridSparseAttention) {
      detail::verify_bundle_security(policy, specs[0], first, /*is_hybrid=*/false, req_sys_sha);
      detail::MkkvGuard probe;
      const mk_status_t st = mk_mkkv_parse(first.blob.data(), first.blob.size(),
                                           policy.strict_bolt_geometry ? 1 : 0, &probe.page);
      if (st != MK_OK) throw_mk(st, "MKKV binary parse failed");
      throw Error(ErrorKind::UnsupportedArchitecture, "MKKV unsupported on inferd family " + target.family);
    }
    detail::check_kv_prec(target.kv_prec);
    std::vector<detail::Bundle> bundles;
    bundles.reserve(specs.size());
    bundles.push_back(std::move(first));
    for (size_t i = 1; i < specs.size(); ++i) {
      auto nxt = detail::load_bundle(policy, specs[i]);
      if (mk_detect_format(nxt.blob.data(), nxt.blob.size()) != MK_FORMAT_MKKV) {
        throw Error(ErrorKind::InvalidRequest, "cannot mix non-MKKV pages in mongrel_kv_pages");
      }
      bundles.push_back(std::move(nxt));
    }

    const auto &tenant = specs[0].tenant_id;
    std::vector<detail::MkkvGuard> pages;
    std::vector<int64_t> deltas;
    uint32_t start_pos = 0u, cursor = 0u, total_tokens = 0u;
    mk_mkkv_scope_t common_scope = MK_SCOPE_FA_5_11_17_23;
    uint16_t common_heads = 0u;
    std::vector<uint16_t> common_layer_ids;
    std::vector<uint16_t> unpop_swa;

    for (size_t i = 0; i < specs.size(); ++i) {
      if (specs[i].tenant_id != tenant) {
        throw Error(ErrorKind::Security, "composed MKKV pages must share identical tenant_id");
      }
      detail::verify_bundle_security(policy, specs[i], bundles[i], /*is_hybrid=*/false, req_sys_sha);
      detail::MkkvGuard g;
      const mk_status_t st = mk_mkkv_parse(bundles[i].blob.data(), bundles[i].blob.size(),
                                           policy.strict_bolt_geometry ? 1 : 0, &g.page);
      if (st != MK_OK) throw_mk(st, "MKKV binary parse failed");

      const uint32_t pos_off = (i == 0u)
                                   ? specs[0].pos_offset.value_or(0u)
                                   : [&] {
                                       if (specs[i].pos_offset && *specs[i].pos_offset != cursor) {
                                         throw Error(ErrorKind::Validation,
                                                     "composed MKKV pos_offset must equal contiguous cursor");
                                       }
                                       return cursor;
                                     }();
      if (i == 0u) start_pos = cursor = pos_off;
      const uint32_t p_orig =
          (bundles[i].manifest.valid && bundles[i].manifest.m.has_captured_token_origin)
              ? bundles[i].manifest.m.captured_token_origin
              : 0u;
      const int64_t delta = static_cast<int64_t>(pos_off) - static_cast<int64_t>(p_orig);

      if (target.layer_kinds.size() != target.num_layers) {
        throw Error(ErrorKind::UnsupportedArchitecture, "MKKV target layer schedule mismatch");
      }
      std::vector<uint16_t> populated;
      populated.reserve(g.page.n_layers);
      size_t covered_global = 0u, covered_swa = 0u;
      for (uint16_t li = 0; li < g.page.n_layers; ++li) {
        const auto &lv = g.page.layers[li];
        if (lv.layer_id >= target.num_layers) {
          throw Error(ErrorKind::UnsupportedArchitecture, "MKKV layer_id exceeds target num_layers");
        }
        const bool is_glob = target.layer_kinds[lv.layer_id] == LayerKind::Global;
        if ((lv.is_global != 0u) != is_glob) {
          throw Error(ErrorKind::UnsupportedArchitecture, "MKKV layer is_global disagrees with target");
        }
        if (g.page.n_kv_heads != target.kv_heads_for_layer(is_glob)) {
          throw Error(ErrorKind::UnsupportedArchitecture, "MKKV n_kv_heads disagrees with target");
        }
        if (lv.head_dim != (is_glob ? target.global_head_dim : target.local_head_dim)) {
          throw Error(ErrorKind::UnsupportedArchitecture, "MKKV layer head_dim disagrees with target");
        }
        if (!is_glob && delta != 0) {
          throw Error(ErrorKind::Validation, "MKKV local SWA layer cannot be RoPE-rebased with non-zero delta_pos");
        }
        if (is_glob && delta != 0 && target.has_k_norm_after_rope) {
          throw Error(ErrorKind::Validation, "MKKV global layer cannot be rebased when K-norm is post-RoPE");
        }
        if (is_glob) ++covered_global;
        else ++covered_swa;
        populated.push_back(lv.layer_id);
      }
      size_t total_global = 0u, total_swa = 0u;
      for (uint16_t lid = 0; lid < target.num_layers; ++lid) {
        if (target.layer_kinds[lid] == LayerKind::Global) ++total_global;
        else if (target.layer_kinds[lid] == LayerKind::SlidingWindow) ++total_swa;
      }
      if (covered_global != total_global) {
        throw Error(ErrorKind::UnsupportedArchitecture,
                    "MKKV page must cover all global attention layers of target model");
      }
      if (covered_swa != 0u && covered_swa != total_swa && g.page.scope != MK_SCOPE_FA_PLUS_22) {
        throw Error(ErrorKind::UnsupportedArchitecture,
                    "MKKV SWA layers must be either all covered or zero covered (sparse global-only)");
      }
      if (specs.size() > 1u && covered_swa > 0u) {
        throw Error(ErrorKind::Validation,
                    "multi-page MKKV stacking is forbidden when local SWA layers are present");
      }
      std::vector<uint16_t> sorted_pop = populated;
      std::sort(sorted_pop.begin(), sorted_pop.end());
      if (std::adjacent_find(sorted_pop.begin(), sorted_pop.end()) != sorted_pop.end()) {
        throw Error(ErrorKind::Validation, "duplicate layer_id in MKKV page");
      }
      if (i == 0u) {
        common_scope = g.page.scope;
        common_heads = g.page.n_kv_heads;
        common_layer_ids = sorted_pop;
        for (uint16_t lid = 0; lid < target.num_layers; ++lid) {
          if (target.layer_kinds[lid] == LayerKind::SlidingWindow &&
              !std::binary_search(sorted_pop.begin(), sorted_pop.end(), lid)) {
            unpop_swa.push_back(lid);
          }
        }
      } else if (g.page.scope != common_scope || g.page.n_kv_heads != common_heads ||
                 sorted_pop != common_layer_ids) {
        throw Error(ErrorKind::Validation,
                    "composed MKKV pages must share scope, n_kv_heads, and exact populated layer set");
      }
      if (g.page.n_tokens > std::numeric_limits<uint32_t>::max() - cursor ||
          g.page.n_tokens > std::numeric_limits<uint32_t>::max() - total_tokens) {
        throw Error(ErrorKind::Validation, "MKKV token offset overflow");
      }
      cursor += g.page.n_tokens;
      total_tokens += g.page.n_tokens;
      if (cursor > policy.max_total_tokens || cursor > target.max_context_tokens) {
        throw Error(ErrorKind::Validation, "MKKV composed end position exceeds context limit");
      }
      pages.push_back(std::move(g));
      deltas.push_back(delta);
    }

    SparseMkkvHydration plan;
    plan.scope = common_scope;
    plan.n_kv_heads = common_heads;
    plan.start_pos = start_pos;
    plan.total_tokens = total_tokens;
    plan.unpopulated_swa_layers = std::move(unpop_swa);

    for (uint16_t li = 0; li < pages[0].page.n_layers; ++li) {
      const auto &meta = pages[0].page.layers[li];
      const size_t n_kv = common_heads, hd = meta.head_dim, tot_t = total_tokens;
      SparseMkkvLayer out;
      out.layer_id = meta.layer_id;
      out.head_dim = meta.head_dim;
      out.is_global = meta.is_global != 0u;
      out.k_htd.assign(n_kv * tot_t * hd, 0.0f);
      out.v_htd.assign(n_kv * tot_t * hd, 0.0f);

      size_t tw = 0u;
      for (size_t pi = 0; pi < pages.size(); ++pi) {
        const auto &pg = pages[pi].page;
        size_t match_idx = pg.n_layers;
        for (size_t k = 0; k < pg.n_layers; ++k) {
          if (pg.layers[k].layer_id == meta.layer_id) { match_idx = k; break; }
        }
        if (match_idx >= pg.n_layers) throw Error(ErrorKind::Validation, "composed MKKV layer mismatch");
        const size_t n = size_t{pg.n_tokens} * n_kv * hd;
        std::vector<float> kt(n), vt(n);
        if (mk_status_t st = mk_mkkv_dequantize_layer(&pg, match_idx, kt.data(), vt.data(), n); st != MK_OK) {
          throw_mk(st, "MKKV dequantize failed");
        }
        if (deltas[pi] != 0 && out.is_global && target.global_rope_dim > 0u) {
          mk_rope_params_t rp{};
          rp.style = target.rope_style;
          rp.head_dim = hd;
          rp.rope_dim = target.global_rope_dim;
          rp.rope_base = target.global_rope_base;
          rp.freq_scale = 1.0;
          rp.has_k_norm_after_rope = target.has_k_norm_after_rope ? 1 : 0;
          if (mk_status_t rst = mk_rope_rebase_keys_f32(kt.data(), size_t{pg.n_tokens} * n_kv, deltas[pi], &rp);
              rst != MK_OK) {
            throw_mk(rst, "MKKV FP64 RoPE rebasing failed");
          }
        }
        detail::transpose_thd_to_htd(kt.data(), out.k_htd.data(), pg.n_tokens, tot_t, tw, n_kv, hd);
        detail::transpose_thd_to_htd(vt.data(), out.v_htd.data(), pg.n_tokens, tot_t, tw, n_kv, hd);
        tw += pg.n_tokens;
      }
      plan.layers.push_back(std::move(out));
    }

    std::vector<std::string> shas;
    for (const auto &b : bundles) shas.push_back(b.blob_sha256);
    std::optional<std::string> eff_sys = req_sys_sha ? req_sys_sha : policy.expected_system_prompt_sha256;
    if (!eff_sys && bundles[0].manifest.valid && bundles[0].manifest.m.has_system_prompt_sha256) {
      eff_sys = detail::mk_str_opt(bundles[0].manifest.m.system_prompt_sha256);
    }
    std::optional<std::string> eff_fp =
        policy.expected_base_fingerprint ? policy.expected_base_fingerprint : specs[0].expected_base_fingerprint;
    if (!eff_fp && bundles[0].manifest.valid && bundles[0].manifest.m.has_base_fingerprint &&
        bundles[0].manifest.m.base_fingerprint.has_vo_basis_sha256) {
      eff_fp = detail::mk_str_opt(bundles[0].manifest.m.base_fingerprint.vo_basis_sha256);
    }
    plan.isolation = compute_isolation_token(tenant, shas, eff_sys, eff_fp, start_pos);
    return plan;
  }

  if (fmt == MK_FORMAT_MHSP) {
    if (target.kind != TargetKind::QwenHybrid) {
      detail::verify_bundle_security(policy, specs[0], first, /*is_hybrid=*/true, req_sys_sha);
      detail::MhspGuard probe;
      if (mk_status_t st = mk_mhsp_decode(first.blob.data(), first.blob.size(), &probe.page); st != MK_OK) {
        throw_mk(st, "MHSP decode failed");
      }
      detail::validate_mhsp_internal(probe.page);
      detail::verify_hybrid_manifest_and_envelope(policy, specs[0], first, probe.page.envelope);
      throw Error(ErrorKind::UnsupportedArchitecture, "MHSP unsupported on inferd family " + target.family);
    }
    if (specs.size() > 1u) throw Error(ErrorKind::InvalidRequest, "MHSP cannot be composed in mongrel_kv_pages");
    if (specs[0].pos_offset && *specs[0].pos_offset != 0u) {
      throw Error(ErrorKind::Validation, "MHSP requires pos_offset == 0");
    }
    detail::check_kv_prec(target.kv_prec);
    if (target.state_bf16) {
      throw Error(ErrorKind::UnsupportedRuntime, "MHSP FP32 recurrent restoration fails closed under STATE_BF16=1");
    }
    detail::verify_bundle_security(policy, specs[0], first, /*is_hybrid=*/true, req_sys_sha);
    detail::MhspGuard g;
    if (mk_status_t st = mk_mhsp_decode(first.blob.data(), first.blob.size(), &g.page); st != MK_OK) {
      throw_mk(st, "MHSP decode failed");
    }
    detail::validate_mhsp_internal(g.page);
    detail::verify_hybrid_manifest_and_envelope(policy, specs[0], first, g.page.envelope);
    const auto &h = g.page.header;
    auto eq = [](const char *name, uint32_t a, uint32_t b) {
      if (a != b) throw Error(ErrorKind::UnsupportedArchitecture, std::string("MHSP ") + name + " mismatch");
    };
    eq("hidden", h.hidden, target.hidden);
    eq("n_layers", h.n_layers, target.num_layers);
    eq("n_qsa", h.n_qsa, target.n_qsa);
    eq("n_gdn", h.n_gdn, target.n_gdn);
    eq("n_kv_heads", h.n_kv_heads, target.num_kv_heads);
    eq("head_dim", h.head_dim, target.global_head_dim);
    eq("idx_hd", h.idx_hd, target.idx_hd);
    eq("idx_kpool", h.idx_kpool, target.idx_kpool);
    eq("ple_index", h.ple_index, target.ple_index);
    eq("hc", h.hc, target.hc);
    eq("gdn_nk", h.gdn_nk, target.gdn_nk);
    eq("gdn_nv", h.gdn_nv, target.gdn_nv);
    eq("gdn_dk", h.gdn_dk, target.gdn_dk);
    eq("gdn_dv", h.gdn_dv, target.gdn_dv);
    eq("gdn_dconv", h.gdn_dconv, target.gdn_dconv);
    eq("ple_conv_k", h.ple_conv_k, target.ple_conv_k);
    eq("ple_ngram", h.ple_ngram, target.ple_ngram);
    eq("vocab", h.vocab, target.vocab);
    if (g.page.envelope.n_pos > target.max_context_tokens || g.page.envelope.n_pos > policy.max_total_tokens) {
      throw Error(ErrorKind::Validation, "MHSP n_pos exceeds context limit");
    }

    Qwen4MhspHydration plan;
    plan.version = g.page.envelope.version;
    plan.recurrent_quant = g.page.envelope.recurrent_quant;
    plan.n_pos = g.page.envelope.n_pos;
    plan.tmax = g.page.envelope.tmax;
    plan.n_kv_heads = h.n_kv_heads;
    plan.head_dim = h.head_dim;
    plan.idx_hd = h.idx_hd;
    plan.ple_ngram = h.ple_ngram;

    std::vector<bool> seen_lids(target.num_layers, false);
    uint32_t seen_qsa = 0u, seen_gdn = 0u;
    bool seen_mtp = false;
    for (size_t i = 0; i < g.page.n_layer_rows; ++i) {
      const auto &l = g.page.layers[i];
      if (l.row.layer_type == MK_MHSP_LAYER_TYPE_QSA || l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
        const bool is_mtp = l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP;
        if (is_mtp) {
          if (h.has_mtp == 0u) {
            throw Error(ErrorKind::Validation, "MHSP MTP layer row present while has_mtp == 0");
          }
          if (seen_mtp) throw Error(ErrorKind::Validation, "duplicate MTP layer row in MHSP page");
          seen_mtp = true;
        } else {
          if (l.row.layer_id >= target.layer_kinds.size() ||
              target.layer_kinds[l.row.layer_id] != LayerKind::Qsa) {
            throw Error(ErrorKind::UnsupportedArchitecture, "MHSP QSA layer_id disagrees with target schedule");
          }
          if (seen_lids[l.row.layer_id]) {
            throw Error(ErrorKind::Validation, "duplicate layer_id in MHSP page");
          }
          seen_lids[l.row.layer_id] = true;
          ++seen_qsa;
          if ((l.row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u && l.row.pool_stride != target.idx_kpool) {
            throw Error(ErrorKind::UnsupportedArchitecture, "MHSP QSA pool_stride disagrees with target idx_kpool");
          }
        }
        if (!l.k_bytes || !l.v_bytes) throw Error(ErrorKind::Validation, "MHSP QSA missing K/V");
        if (!is_mtp && (plan.n_pos > 0u || l.row.n_pool > 0u) && !l.indexer_ring) {
          throw Error(ErrorKind::Validation, "MHSP QSA missing required indexer ring");
        }
        const size_t n = size_t{plan.n_pos} * h.n_kv_heads * h.head_dim;
        std::vector<float> kt(n), vt(n);
        if (n > 0u) {
          if (mk_status_t st = mk_hybrid_kv_dequantize(l.k_bytes, l.kv_bytes_len, h.kv_type,
                                                       plan.n_pos, h.n_kv_heads, h.head_dim, kt.data(), n);
              st != MK_OK) throw_mk(st, "MHSP K dequantize failed");
          if (mk_status_t st = mk_hybrid_kv_dequantize(l.v_bytes, l.kv_bytes_len, h.kv_type,
                                                       plan.n_pos, h.n_kv_heads, h.head_dim, vt.data(), n);
              st != MK_OK) throw_mk(st, "MHSP V dequantize failed");
        }
        Qwen4QsaLayer q;
        q.layer_id = l.row.layer_id;
        q.is_mtp = is_mtp;
        q.pool_stride = l.row.pool_stride;
        q.n_pool = l.row.n_pool;
        q.k_htd.assign(n, 0.0f);
        q.v_htd.assign(n, 0.0f);
        if (n > 0u) {
          detail::transpose_thd_to_htd(kt.data(), q.k_htd.data(), plan.n_pos, plan.n_pos, 0u, h.n_kv_heads, h.head_dim);
          detail::transpose_thd_to_htd(vt.data(), q.v_htd.data(), plan.n_pos, plan.n_pos, 0u, h.n_kv_heads, h.head_dim);
        }
        if (l.indexer_ring) {
          q.raw_index_tail = extract_mhsp_raw_index_tail(l.indexer_ring, l.indexer_ring_len, plan.n_pos,
                                                         l.row.pool_stride, h.idx_hd);
          q.raw_index_tail_len = plan.n_pos % std::max(l.row.pool_stride, uint32_t{1});
        }
        if (l.indexer_pooled_keys && l.indexer_pooled_len > 0u) {
          q.pooled_index_keys.assign(l.indexer_pooled_keys, l.indexer_pooled_keys + l.indexer_pooled_len);
        }
        plan.qsa_layers.push_back(std::move(q));
      } else if (l.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
        if (l.row.layer_id >= target.layer_kinds.size() || target.layer_kinds[l.row.layer_id] != LayerKind::Gdn) {
          throw Error(ErrorKind::UnsupportedArchitecture, "MHSP GDN layer_id disagrees with target schedule");
        }
        if (seen_lids[l.row.layer_id]) {
          throw Error(ErrorKind::Validation, "duplicate layer_id in MHSP page");
        }
        seen_lids[l.row.layer_id] = true;
        ++seen_gdn;
        if (plan.n_pos > 0u && (!l.gdn_conv_state || !l.gdn_state)) {
          throw Error(ErrorKind::Validation, "MHSP GDN missing required conv_state or recurrent_state");
        }
        Qwen4GdnLayer gd;
        gd.layer_id = l.row.layer_id;
        if (l.gdn_conv_state && l.gdn_conv_len > 0u) gd.conv_state.assign(l.gdn_conv_state, l.gdn_conv_state + l.gdn_conv_len);
        if (l.gdn_state && l.gdn_state_len > 0u) gd.recurrent_state.assign(l.gdn_state, l.gdn_state + l.gdn_state_len);
        plan.gdn_layers.push_back(std::move(gd));
      } else {
        throw Error(ErrorKind::Validation, "unknown MHSP layer_type");
      }
    }
    if (seen_qsa != target.n_qsa || seen_gdn != target.n_gdn) {
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "MHSP layer coverage incomplete for target QSA/GDN schedule");
    }
    if (g.page.ple_conv && g.page.ple_conv_len > 0u) {
      plan.ple_conv.assign(g.page.ple_conv, g.page.ple_conv + g.page.ple_conv_len);
    }
    if (g.page.tok_hist && g.page.tok_hist_len > 0u) {
      plan.tok_hist.assign(g.page.tok_hist, g.page.tok_hist + g.page.tok_hist_len);
    }
    plan.ple_token_history = trailing_ple_token_history(g.page.tok_hist, g.page.tok_hist_len, h.ple_ngram, target.ple_eos_token);
    if (g.page.last_h_nextn && g.page.last_h_nextn_len > 0u) {
      plan.last_h_nextn.assign(g.page.last_h_nextn, g.page.last_h_nextn + g.page.last_h_nextn_len);
    }
    std::optional<std::string> eff_sys = req_sys_sha ? req_sys_sha : policy.expected_system_prompt_sha256;
    if (!eff_sys && first.manifest.valid && first.manifest.m.has_system_prompt_sha256) {
      eff_sys = detail::mk_str_opt(first.manifest.m.system_prompt_sha256);
    }
    std::optional<std::string> eff_fp =
        policy.expected_base_fingerprint ? policy.expected_base_fingerprint : specs[0].expected_base_fingerprint;
    if (!eff_fp && first.manifest.valid && first.manifest.m.has_base_fingerprint &&
        first.manifest.m.base_fingerprint.has_vo_basis_sha256) {
      eff_fp = detail::mk_str_opt(first.manifest.m.base_fingerprint.vo_basis_sha256);
    }
    plan.isolation = compute_isolation_token(specs[0].tenant_id, {first.blob_sha256}, eff_sys, eff_fp, 0u);
    return plan;
  }

  if (fmt == MK_FORMAT_CHSP) {
    if (target.kind != TargetKind::Cascade3) {
      detail::verify_bundle_security(policy, specs[0], first, /*is_hybrid=*/true, req_sys_sha);
      detail::ChspGuard probe;
      if (mk_status_t st = mk_chsp_decode(first.blob.data(), first.blob.size(), &probe.page); st != MK_OK) {
        throw_mk(st, "CHSP decode failed");
      }
      detail::verify_hybrid_manifest_and_envelope(policy, specs[0], first, probe.page.envelope);
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "CHSP Cascade 3 pages are unsupported on inferd family " + target.family);
    }
    if (specs.size() > 1u) throw Error(ErrorKind::InvalidRequest, "CHSP cannot be composed in mongrel_kv_pages");
    if (specs[0].pos_offset && *specs[0].pos_offset != 0u) {
      throw Error(ErrorKind::Validation, "CHSP requires pos_offset == 0");
    }
    detail::check_kv_prec(target.kv_prec);
    detail::verify_bundle_security(policy, specs[0], first, /*is_hybrid=*/true, req_sys_sha);
    detail::ChspGuard g;
    if (mk_status_t st = mk_chsp_decode(first.blob.data(), first.blob.size(), &g.page); st != MK_OK) {
      throw_mk(st, "CHSP decode failed");
    }
    detail::verify_hybrid_manifest_and_envelope(policy, specs[0], first, g.page.envelope);
    const auto &h = g.page.header;
    auto eq_chsp = [](const char *name, uint32_t a, uint32_t b) {
      if (a != b) throw Error(ErrorKind::UnsupportedArchitecture, std::string("CHSP ") + name + " mismatch");
    };
    eq_chsp("hidden", h.hidden, target.hidden);
    eq_chsp("n_mamba", h.n_mamba, target.n_mamba);
    eq_chsp("n_attn", h.n_attn, target.n_attn);
    eq_chsp("n_heads", h.n_heads, target.n_heads);
    eq_chsp("n_kv_heads", h.n_kv_heads, target.num_kv_heads);
    eq_chsp("head_dim", h.head_dim, target.global_head_dim);
    eq_chsp("rope_dim", h.rope_dim, target.rope_dim);
    eq_chsp("ssm_conv_kernel", h.ssm_conv_kernel, target.ssm_conv_kernel);
    eq_chsp("ssm_inner_size", h.ssm_inner_size, target.ssm_inner_size);
    eq_chsp("ssm_n_groups", h.ssm_n_groups, target.ssm_n_groups);
    eq_chsp("ssm_state_size", h.ssm_state_size, target.ssm_state_size);
    eq_chsp("ssm_n_heads", h.ssm_n_heads, target.ssm_n_heads);
    eq_chsp("ssm_head_dim", h.ssm_head_dim, target.ssm_head_dim);
    if (std::string_view(reinterpret_cast<const char *>(h.layer_pattern), h.layer_pattern_len) != target.layer_pattern) {
      throw Error(ErrorKind::UnsupportedArchitecture, "CHSP layer_pattern mismatch");
    }
    if (g.page.n_mamba_layers != h.n_mamba || g.page.n_attn_layers != h.n_attn) {
      throw Error(ErrorKind::Validation, "CHSP layer counts disagree with header");
    }
    if (g.page.envelope.n_pos > target.max_context_tokens || g.page.envelope.n_pos > policy.max_total_tokens) {
      throw Error(ErrorKind::Validation, "CHSP n_pos exceeds context limit");
    }
    CascadeChspHydration plan;
    plan.version = g.page.envelope.version;
    plan.recurrent_quant = g.page.envelope.recurrent_quant;
    plan.n_pos = g.page.envelope.n_pos;
    plan.tmax = g.page.envelope.tmax;
    plan.n_kv_heads = h.n_kv_heads;
    plan.head_dim = h.head_dim;
    plan.rope_dim = h.rope_dim;
    for (size_t i = 0; i < g.page.n_mamba_layers; ++i) {
      const auto &m = g.page.mamba_layers[i];
      CascadeMambaLayer out;
      out.mamba_idx = i;
      out.conv_state.assign(m.conv_state, m.conv_state + m.conv_len);
      out.ssm_state.assign(m.ssm_state, m.ssm_state + m.ssm_len);
      plan.mamba_layers.push_back(std::move(out));
    }
    for (size_t i = 0; i < g.page.n_attn_layers; ++i) {
      const auto &a = g.page.attn_layers[i];
      const size_t n = size_t{plan.n_pos} * h.n_kv_heads * h.head_dim;
      std::vector<float> kt(n), vt(n);
      if (n > 0u) {
        if (mk_status_t st = mk_hybrid_kv_dequantize(a.k_bytes, a.kv_bytes_len, h.kv_type,
                                                     plan.n_pos, h.n_kv_heads, h.head_dim, kt.data(), n);
            st != MK_OK) throw_mk(st, "CHSP K dequantize failed");
        if (mk_status_t st = mk_hybrid_kv_dequantize(a.v_bytes, a.kv_bytes_len, h.kv_type,
                                                     plan.n_pos, h.n_kv_heads, h.head_dim, vt.data(), n);
            st != MK_OK) throw_mk(st, "CHSP V dequantize failed");
      }
      CascadeAttnLayer out;
      out.attn_idx = i;
      out.k_htd.assign(n, 0.0f);
      out.v_htd.assign(n, 0.0f);
      if (n > 0u) {
        detail::transpose_thd_to_htd(kt.data(), out.k_htd.data(), plan.n_pos, plan.n_pos, 0u, h.n_kv_heads, h.head_dim);
        detail::transpose_thd_to_htd(vt.data(), out.v_htd.data(), plan.n_pos, plan.n_pos, 0u, h.n_kv_heads, h.head_dim);
      }
      plan.attn_layers.push_back(std::move(out));
    }
    if (g.page.last_hidden && g.page.last_hidden_len > 0u) {
      plan.last_hidden.assign(g.page.last_hidden, g.page.last_hidden + g.page.last_hidden_len);
    }
    std::optional<std::string> eff_sys = req_sys_sha ? req_sys_sha : policy.expected_system_prompt_sha256;
    if (!eff_sys && first.manifest.valid && first.manifest.m.has_system_prompt_sha256) {
      eff_sys = detail::mk_str_opt(first.manifest.m.system_prompt_sha256);
    }
    std::optional<std::string> eff_fp =
        policy.expected_base_fingerprint ? policy.expected_base_fingerprint : specs[0].expected_base_fingerprint;
    if (!eff_fp && first.manifest.valid && first.manifest.m.has_base_fingerprint &&
        first.manifest.m.base_fingerprint.has_vo_basis_sha256) {
      eff_fp = detail::mk_str_opt(first.manifest.m.base_fingerprint.vo_basis_sha256);
    }
    plan.isolation = compute_isolation_token(specs[0].tenant_id, {first.blob_sha256}, eff_sys, eff_fp, 0u);
    return plan;
  }

  throw Error(ErrorKind::Validation, "unrecognized MongrelKV binary page magic");
}

// Packs a single row of float values into inferd's KV8 (Precision::I8 + float scale per (head, slot)) format.
inline float pack_kv8_row(const float *src, size_t hd, int8_t *dst) {
  float amax = 0.0f;
  for (size_t d = 0; d < hd; ++d) {
    if (!std::isfinite(src[d])) throw Error(ErrorKind::Validation, "non-finite value during KV8 packing");
    amax = std::max(amax, std::fabs(src[d]));
  }
  const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
  const float inv = scale > 0.0f ? (127.0f / amax) : 0.0f;
  for (size_t d = 0; d < hd; ++d) {
    if (scale == 0.0f) {
      dst[d] = 0;
    } else {
      long q = std::lround(src[d] * inv);
      dst[d] = static_cast<int8_t>(std::clamp<long>(q, -127, 127));
    }
  }
  return scale;
}

// Direct live hydration into any inferd Model implementing core::CacheView (real Metal Qwen35 + CacheStore dense or
// Elastic sparse views, and Linux host StubModels). Walks CacheLayout::walk_block / walk_slot in lockstep with
// CacheView::block_regions / slot_regions so every byte lands at the exact kernel-read offset.
inline void hydrate_into_cache_view(
    core::CacheView &view,
    const std::vector<int> &blocks,
    int slot,
    const TargetSpec &target,
    const HydratedPrefix &hydrated,
    const std::vector<std::pair<int, size_t>> *qsa_chunks = nullptr,
    int qsa_ratio = 4) {
  const core::CacheLayout &lay = view.layout();
  const int blk_toks = lay.page_tokens > 0 ? lay.page_tokens : KV_BLOCK;
  const size_t ns_dummy = std::max<size_t>(blocks.size(), 1u) * static_cast<size_t>(blk_toks);

  struct BlockReg { int spec; bool scale; int plane; size_t bytes; char *ptr; };
  auto collect_block = [&](int b) -> std::vector<BlockReg> {
    std::vector<BlockReg> meta;
    // Match exact walk_block order (pool -> plane -> pass(data,scale) -> side(0,1)).
    const int P = lay.pools();
    for (int p = 0; p < P; ++p) {
      const int si[2] = {lay.find(p, 0), lay.find(p, 1)};
      int planes = 0;
      for (int s : si) if (s >= 0 && lay.specs[s].planes > planes) planes = lay.specs[s].planes;
      for (int h = 0; h < planes; ++h) {
        for (int pass = 0; pass < 2; ++pass) {
          for (int s : si) {
            if (s < 0 || h >= lay.specs[s].planes || (pass && !lay.specs[s].scales)) continue;
            const auto &c = lay.specs[s];
            const size_t n = pass ? c.plane_block_scale_bytes() : c.plane_block_bytes();
            meta.push_back({s, pass != 0, h, n, nullptr});
          }
        }
      }
    }
    size_t idx = 0u;
    view.block_regions(b, [&](char *ptr, size_t bytes) {
      if (idx >= meta.size() || meta[idx].bytes != bytes) {
        throw Error(ErrorKind::Validation, "CacheView::block_regions disagrees with CacheLayout::walk_block");
      }
      meta[idx++].ptr = ptr;
    });
    if (idx != meta.size()) {
      throw Error(ErrorKind::Validation, "CacheView::block_regions emitted fewer regions than CacheLayout");
    }
    return meta;
  };

  struct SlotReg { int spec; size_t bytes; char *ptr; };
  auto collect_slot = [&](int s) -> std::vector<SlotReg> {
    std::vector<SlotReg> meta;
    for (size_t i = 0; i < lay.specs.size(); ++i) {
      if (!lay.specs[i].paged()) meta.push_back({static_cast<int>(i), lay.specs[i].per_slot, nullptr});
    }
    size_t idx = 0u;
    view.slot_regions(s, [&](char *ptr, size_t bytes) {
      if (idx >= meta.size() || meta[idx].bytes != bytes) {
        throw Error(ErrorKind::Validation, "CacheView::slot_regions disagrees with CacheLayout::walk_slot");
      }
      meta[idx++].ptr = ptr;
    });
    if (idx != meta.size()) {
      throw Error(ErrorKind::Validation, "CacheView::slot_regions emitted fewer regions than CacheLayout");
    }
    return meta;
  };
  (void)ns_dummy;

  if (std::holds_alternative<SparseMkkvHydration>(hydrated)) {
    const auto &plan = std::get<SparseMkkvHydration>(hydrated);
    if (!plan.unpopulated_swa_layers.empty()) {
      throw Error(ErrorKind::UnsupportedRuntime,
                  "Metal PagedWindow attention does not yet mask unpopulated SWA prefix slots (full-layer MKKV or CUDA GL required)");
    }
    const uint32_t end_pos = plan.start_pos + plan.total_tokens;
    const size_t need_blocks = (static_cast<size_t>(end_pos) + static_cast<size_t>(blk_toks) - 1u) /
                               static_cast<size_t>(blk_toks);
    if (blocks.size() < need_blocks) {
      throw Error(ErrorKind::Validation, "insufficient allocated KV blocks for MKKV hydration");
    }
    std::unordered_map<int, const SparseMkkvLayer *> by_layer;
    for (const auto &l : plan.layers) by_layer[l.layer_id] = &l;

    for (size_t bi = 0; bi < need_blocks; ++bi) {
      auto regs = collect_block(blocks[bi]);
      // Zero entire block first so untouched PagedWindow SWA layers and partial-block tails never leak stale data.
      for (auto &r : regs) std::memset(r.ptr, 0, r.bytes);
      // Pair data and scale regions per (spec, plane).
      for (size_t ri = 0; ri < regs.size(); ++ri) {
        const auto &r = regs[ri];
        if (r.scale) continue;
        const auto &cs = lay.specs[r.spec];
        if (cs.kind != core::CacheKind::PagedKV && cs.kind != core::CacheKind::PagedWindow) continue;
        auto it = by_layer.find(cs.layer);
        if (it == by_layer.end()) continue;
        const SparseMkkvLayer &src = *it->second;
        if (cs.row_elems != src.head_dim || r.plane >= plan.n_kv_heads) {
          throw Error(ErrorKind::UnsupportedArchitecture, "CacheView layer shape disagrees with MKKV layer");
        }
        float *scale_ptr = nullptr;
        if (cs.scales) {
          for (const auto &sr : regs) {
            if (sr.scale && sr.spec == r.spec && sr.plane == r.plane) {
              scale_ptr = reinterpret_cast<float *>(sr.ptr);
              break;
            }
          }
          if (!scale_ptr) throw Error(ErrorKind::Validation, "missing KV8 scale region in CacheView");
        }
        const std::vector<float> &vec = (cs.side == 0) ? src.k_htd : src.v_htd;
        const uint32_t blk_start = static_cast<uint32_t>(bi * static_cast<size_t>(blk_toks));
        for (int off = 0; off < blk_toks; ++off) {
          const uint32_t pos = blk_start + static_cast<uint32_t>(off);
          if (pos < plan.start_pos || pos >= end_pos) continue;
          const size_t t_rel = pos - plan.start_pos;
          const float *row = vec.data() + (size_t{static_cast<size_t>(r.plane)} * plan.total_tokens + t_rel) * src.head_dim;
          if (cs.prec == core::Precision::I8) {
            auto *dst = reinterpret_cast<int8_t *>(r.ptr) + size_t{static_cast<size_t>(off)} * src.head_dim;
            scale_ptr[off] = pack_kv8_row(row, src.head_dim, dst);
          } else if (cs.prec == core::Precision::BF16) {
            auto bf = narrow_f32_checked(row, src.head_dim, false);
            std::memcpy(r.ptr + size_t{static_cast<size_t>(off)} * src.head_dim * 2u, bf.data(), bf.size() * 2u);
          } else {
            throw Error(ErrorKind::UnsupportedRuntime, "unsupported KV precision in CacheView for MKKV");
          }
        }
      }
    }
    return;
  }

  if (std::holds_alternative<Qwen4MhspHydration>(hydrated)) {
    const auto &plan = std::get<Qwen4MhspHydration>(hydrated);
    const size_t need_blocks = (static_cast<size_t>(plan.n_pos) + static_cast<size_t>(blk_toks) - 1u) /
                               static_cast<size_t>(blk_toks);
    if (blocks.size() < need_blocks) {
      throw Error(ErrorKind::Validation, "insufficient allocated KV blocks for MHSP hydration");
    }
    std::unordered_map<int, const Qwen4QsaLayer *> qsa_by_layer;
    const Qwen4QsaLayer *mtp_layer = nullptr;
    for (const auto &q : plan.qsa_layers) {
      if (q.is_mtp) mtp_layer = &q;
      else qsa_by_layer[q.layer_id] = &q;
    }
    // Map QSA layer_id -> ordinal index among QSA layers (for qsa_chunks indexing).
    std::unordered_map<int, int> qsa_ord;
    int ord = 0;
    for (uint16_t lid = 0; lid < target.layer_kinds.size(); ++lid) {
      if (target.layer_kinds[lid] == LayerKind::Qsa) qsa_ord[lid] = ord++;
    }
    int first_qsa_pool = -1;
    for (const auto &cs : lay.specs) {
      if (cs.kind == core::CacheKind::PagedIndex && (first_qsa_pool < 0 || cs.pool < first_qsa_pool)) {
        first_qsa_pool = cs.pool;
      }
    }
    std::unordered_map<int, const Qwen4GdnLayer *> gdn_by_layer;
    for (const auto &g : plan.gdn_layers) gdn_by_layer[g.layer_id] = &g;

    for (size_t bi = 0; bi < need_blocks; ++bi) {
      auto regs = collect_block(blocks[bi]);
      for (auto &r : regs) std::memset(r.ptr, 0, r.bytes);
      const uint32_t blk_start = static_cast<uint32_t>(bi * static_cast<size_t>(blk_toks));

      // 1. PagedKV (QSA + optional MTP K/V).
      for (const auto &r : regs) {
        if (r.scale) continue;
        const auto &cs = lay.specs[r.spec];
        if (cs.kind != core::CacheKind::PagedKV) continue;
        const Qwen4QsaLayer *src = nullptr;
        if (cs.layer >= 0) {
          auto it = qsa_by_layer.find(cs.layer);
          if (it != qsa_by_layer.end()) src = it->second;
        } else if ((cs.name == "mtp.k" || cs.name == "mtp.v") && mtp_layer) {
          src = mtp_layer;
        }
        if (!src) continue;
        float *scale_ptr = nullptr;
        if (cs.scales) {
          for (const auto &sr : regs) {
            if (sr.scale && sr.spec == r.spec && sr.plane == r.plane) {
              scale_ptr = reinterpret_cast<float *>(sr.ptr);
              break;
            }
          }
          if (!scale_ptr) throw Error(ErrorKind::Validation, "missing KV8 scale region in CacheView");
        }
        const std::vector<float> &vec = (cs.side == 0) ? src->k_htd : src->v_htd;
        for (int off = 0; off < blk_toks; ++off) {
          const uint32_t pos = blk_start + static_cast<uint32_t>(off);
          if (pos >= plan.n_pos) break;
          const float *row = vec.data() + (size_t{static_cast<size_t>(r.plane)} * plan.n_pos + pos) * plan.head_dim;
          if (cs.prec == core::Precision::I8) {
            auto *dst = reinterpret_cast<int8_t *>(r.ptr) + size_t{static_cast<size_t>(off)} * plan.head_dim;
            scale_ptr[off] = pack_kv8_row(row, plan.head_dim, dst);
          } else if (cs.prec == core::Precision::BF16) {
            auto bf = narrow_f32_checked(row, plan.head_dim, false);
            std::memcpy(r.ptr + size_t{static_cast<size_t>(off)} * plan.head_dim * 2u, bf.data(), bf.size() * 2u);
          } else {
            throw Error(ErrorKind::UnsupportedRuntime, "unsupported KV precision in CacheView for MHSP");
          }
        }
      }

      // 2. PagedIndex (QSA raw indexer ring tail + pooled keys via exact qsa_chunks offsets).
      if (qsa_chunks && !qsa_chunks->empty() && first_qsa_pool >= 0) {
        const size_t n_qsa_lay = qsa_chunks->size() / 2u;
        const int H = static_cast<int>(plan.n_kv_heads);
        auto find_qsa_ptr = [&](std::pair<int, size_t> ch) -> std::pair<char *, size_t> {
          const int reg_idx = ch.first;
          const int pl = reg_idx / (2 * H);
          const int side = (reg_idx / H) % 2;
          const int plane = reg_idx % H;
          const int want_pool = first_qsa_pool + pl;
          for (const auto &r : regs) {
            if (!r.scale && lay.specs[r.spec].pool == want_pool && lay.specs[r.spec].side == side && r.plane == plane) {
              if (ch.second > r.bytes) throw Error(ErrorKind::Validation, "qsa_chunks offset exceeds region");
              return {r.ptr + ch.second, r.bytes - ch.second};
            }
          }
          return {nullptr, 0u};
        };
        for (const auto &q : plan.qsa_layers) {
          if (q.is_mtp) continue;
          auto oit = qsa_ord.find(q.layer_id);
          if (oit == qsa_ord.end() || static_cast<size_t>(oit->second) >= n_qsa_lay) continue;
          const size_t qi = static_cast<size_t>(oit->second);
          // Raw indexer tail keys (in the final block covering [n_pos - tail_len .. n_pos)).
          if (!q.raw_index_tail.empty() && q.raw_index_tail_len > 0u) {
            auto [dst, avail] = find_qsa_ptr((*qsa_chunks)[qi]);
            if (dst) {
              const uint32_t tail_base = plan.n_pos - q.raw_index_tail_len;
              for (uint32_t m = 0; m < q.raw_index_tail_len; ++m) {
                const uint32_t pos = tail_base + m;
                if (pos < blk_start || pos >= blk_start + static_cast<uint32_t>(blk_toks)) continue;
                const size_t byte_off = size_t{pos - blk_start} * plan.idx_hd * 2u;
                if (byte_off + size_t{plan.idx_hd} * 2u > avail) {
                  throw Error(ErrorKind::Validation, "MHSP raw indexer tail exceeds PagedIndex chunk");
                }
                auto bf = narrow_f32_checked(q.raw_index_tail.data() + size_t{m} * plan.idx_hd, plan.idx_hd, false);
                std::memcpy(dst + byte_off, bf.data(), bf.size() * 2u);
              }
            }
          }
          // Pooled indexer keys ([n_pool][idx_hd], qsa_ratio tokens per group).
          if (!q.pooled_index_keys.empty() && q.n_pool > 0u && qsa_ratio > 0) {
            auto [dst, avail] = find_qsa_ptr((*qsa_chunks)[n_qsa_lay + qi]);
            if (dst) {
              const uint32_t groups_per_blk = static_cast<uint32_t>(blk_toks / qsa_ratio);
              const uint32_t grp_start = static_cast<uint32_t>(bi) * groups_per_blk;
              for (uint32_t g = 0; g < groups_per_blk; ++g) {
                const uint32_t gi = grp_start + g;
                if (gi >= q.n_pool) break;
                const size_t byte_off = size_t{g} * plan.idx_hd * 2u;
                if (byte_off + size_t{plan.idx_hd} * 2u > avail) {
                  throw Error(ErrorKind::Validation, "MHSP pooled indexer keys exceed PagedIndex chunk");
                }
                auto bf = narrow_f32_checked(q.pooled_index_keys.data() + size_t{gi} * plan.idx_hd, plan.idx_hd, false);
                std::memcpy(dst + byte_off, bf.data(), bf.size() * 2u);
              }
            }
          }
        }
      }
    }

    // 3. Slot state (PLE history + GDN conv BF16 + GDN SSM FP32).
    if (slot >= 0) {
      auto sregs = collect_slot(slot);
      for (auto &sr : sregs) {
        std::memset(sr.ptr, 0, sr.bytes);
        const auto &cs = lay.specs[sr.spec];
        if (cs.kind == core::CacheKind::SlotFixed && cs.name == "ple") {
          if (!plan.ple_conv.empty()) {
            auto bf = narrow_f32_checked(plan.ple_conv.data(), plan.ple_conv.size(), false);
            const size_t nb = bf.size() * 2u;
            if (nb > sr.bytes) throw Error(ErrorKind::Validation, "MHSP ple_conv exceeds SlotFixed ple buffer");
            std::memcpy(sr.ptr, bf.data(), nb);
          }
        } else if (cs.kind == core::CacheKind::SlotRecurrent) {
          auto it = gdn_by_layer.find(cs.layer);
          if (it == gdn_by_layer.end()) continue;
          const Qwen4GdnLayer &gd = *it->second;
          const bool is_conv = cs.name.size() >= 5u && cs.name.compare(cs.name.size() - 5u, 5u, ".conv") == 0;
          const bool is_ssm = cs.name.size() >= 4u && cs.name.compare(cs.name.size() - 4u, 4u, ".ssm") == 0;
          if (is_conv && !gd.conv_state.empty()) {
            auto bf = narrow_f32_checked(gd.conv_state.data(), gd.conv_state.size(), false);
            const size_t nb = bf.size() * 2u;
            if (nb != sr.bytes) throw Error(ErrorKind::Validation, "MHSP GDN conv_state size disagrees with slot spec");
            std::memcpy(sr.ptr, bf.data(), nb);
          } else if (is_ssm && !gd.recurrent_state.empty()) {
            for (float v : gd.recurrent_state) {
              if (!std::isfinite(v)) throw Error(ErrorKind::Validation, "non-finite MHSP GDN recurrent_state");
            }
            const size_t nb = gd.recurrent_state.size() * sizeof(float);
            if (nb != sr.bytes) {
              throw Error(ErrorKind::UnsupportedRuntime,
                          "MHSP GDN FP32 recurrent_state bytes disagree with slot spec (STATE_BF16 unsupported)");
            }
            std::memcpy(sr.ptr, gd.recurrent_state.data(), nb);
          }
        }
      }
    }
    return;
  }

  throw Error(ErrorKind::UnsupportedArchitecture, "CHSP hydration is unsupported on inferd CacheView");
}

// Builds a live Scheduler::mongrel_kv_hydrate callback bound to Policy + TargetSpec (and optional QSA chunk table).
// Returns a generic callable that converts implicitly to Scheduler::mongrel_kv_hydrate without pulling scheduler.h into this header.
inline auto make_scheduler_hydrator(Policy policy,
                                    TargetSpec target,
                                    std::vector<std::pair<int, size_t>> qsa_chunks = {},
                                    int qsa_ratio = 4) {
  return [policy = std::move(policy), target = std::move(target), qsa_chunks = std::move(qsa_chunks),
          qsa_ratio](auto &seq, Model &model, int &out_end_pos, std::vector<int> &out_prefix_tokens) -> std::string {
    try {
      std::vector<PageSpec> specs;
      specs.reserve(seq.req.mongrel_kv_pages.size());
      for (const auto &ps : seq.req.mongrel_kv_pages) specs.push_back(PageSpec::from_request_spec(ps));
      const std::optional<std::string> sys_sha =
          seq.req.mongrel_kv_sys_sha.empty() ? std::nullopt : std::optional<std::string>(seq.req.mongrel_kv_sys_sha);
      HydratedPrefix hydrated = load_and_hydrate(policy, target, specs, sys_sha);
      auto ct_eq_salt = [](const std::string &a, const std::string &b) {
        return a.size() == b.size() && mk_ct_eq(a.data(), b.data(), a.size()) != 0;
      };
      // Validate start_pos, isolation salt, and target format BEFORE mutating CacheView memory (atomic failure).
      if (std::holds_alternative<SparseMkkvHydration>(hydrated)) {
        const auto &p = std::get<SparseMkkvHydration>(hydrated);
        if (p.start_pos != 0u) {
          return "error: invalid_mongrel_kv_page: live scheduler admission requires pos_offset == 0";
        }
        if (!ct_eq_salt(p.isolation.isolation_key, seq.req.mongrel_kv_salt)) {
          return "error: mongrel_kv_security_error: isolation salt mismatch between frontend and engine";
        }
        hydrate_into_cache_view(model, seq.blocks, seq.slot, target, hydrated,
                                qsa_chunks.empty() ? nullptr : &qsa_chunks, qsa_ratio);
        out_end_pos = static_cast<int>(p.total_tokens);
        out_prefix_tokens.assign(static_cast<size_t>(out_end_pos), 0);
      } else if (std::holds_alternative<Qwen4MhspHydration>(hydrated)) {
        const auto &p = std::get<Qwen4MhspHydration>(hydrated);
        if (!ct_eq_salt(p.isolation.isolation_key, seq.req.mongrel_kv_salt)) {
          return "error: mongrel_kv_security_error: isolation salt mismatch between frontend and engine";
        }
        hydrate_into_cache_view(model, seq.blocks, seq.slot, target, hydrated,
                                qsa_chunks.empty() ? nullptr : &qsa_chunks, qsa_ratio);
        out_end_pos = static_cast<int>(p.n_pos);
        out_prefix_tokens.resize(static_cast<size_t>(out_end_pos), 0);
        for (size_t i = 0; i < p.tok_hist.size() && i < out_prefix_tokens.size(); ++i) {
          out_prefix_tokens[i] = static_cast<int>(p.tok_hist[i]);
        }
      } else {
        return "error: unsupported_mongrel_kv_architecture: CHSP is unsupported";
      }
      return "";
    } catch (const Error &e) {
      return std::string("error: ") + std::string(e.code()) + ": " + e.what();
    } catch (const std::exception &e) {
      return std::string("error: invalid_mongrel_kv_page: ") + e.what();
    }
  };
}

// Host-side paged KV & recurrent state pool matching inferd's core::CacheLayout (head-plane [Hkv][slots][Dh],
// KV8 I8+scales or BF16, CacheKind::PagedWindow kAbsentBlock on untouched SWA layers, immutable rollback floor).
class InferdPagedKvPool final {
public:
  struct PagedLayer final {
    core::CacheKind kind = core::CacheKind::PagedKV;
    core::Precision prec = core::Precision::BF16;
    uint16_t layer_id = 0;
    uint16_t n_kv_heads = 0;
    uint16_t head_dim = 0;
    uint32_t populated_tokens = 0;
    std::vector<int> block_table; // kAbsentBlock (-1) on untouched PagedWindow SWA layers
    std::vector<uint16_t> k_bf16, v_bf16;
    std::vector<int8_t> k_i8, v_i8;
    std::vector<float> k_scales, v_scales;
  };

  void inject_sparse(const TargetSpec &target, const SparseMkkvHydration &plan, int kv_block = KV_BLOCK) {
    detail::check_kv_prec(target.kv_prec);
    if (kv_block <= 0) throw Error(ErrorKind::Validation, "kv_block must be positive");
    if (plan.start_pos > std::numeric_limits<uint32_t>::max() - plan.total_tokens) {
      throw Error(ErrorKind::Validation, "sparse KV injection start_pos + total_tokens overflows u32");
    }
    const uint32_t end_pos = plan.start_pos + plan.total_tokens;
    const uint32_t block_u = static_cast<uint32_t>(kv_block);
    if (end_pos > std::numeric_limits<uint32_t>::max() - (block_u - 1u)) {
      throw Error(ErrorKind::Validation, "sparse KV block count overflows u32");
    }
    const uint32_t n_blocks = (end_pos + block_u - 1u) / block_u;
    const size_t slots = size_t{n_blocks} * static_cast<size_t>(kv_block);

    std::vector<PagedLayer> staged(target.num_layers);
    for (uint16_t lid = 0; lid < target.num_layers; ++lid) {
      const bool glob = target.layer_kinds[lid] == LayerKind::Global;
      staged[lid].kind = glob ? core::CacheKind::PagedKV : core::CacheKind::PagedWindow;
      staged[lid].prec = target.kv_prec;
      staged[lid].layer_id = lid;
      staged[lid].n_kv_heads = target.kv_heads_for_layer(glob);
      staged[lid].head_dim = glob ? target.global_head_dim : target.local_head_dim;
      staged[lid].block_table.assign(n_blocks, kAbsentBlock);
    }

    for (const auto &l : plan.layers) {
      if (l.layer_id >= staged.size()) {
        throw Error(ErrorKind::UnsupportedArchitecture, "staged MKKV layer_id out of range");
      }
      auto &dst = staged[l.layer_id];
      const size_t n_kv = plan.n_kv_heads, hd = l.head_dim, tot_t = plan.total_tokens;
      for (uint32_t b = 0; b < n_blocks; ++b) dst.block_table[b] = static_cast<int>(b);
      dst.populated_tokens = plan.total_tokens;
      if (target.kv_prec == core::Precision::I8) {
        dst.k_i8.assign(n_kv * slots * hd, 0);
        dst.v_i8.assign(n_kv * slots * hd, 0);
        dst.k_scales.assign(n_kv * slots, 0.0f);
        dst.v_scales.assign(n_kv * slots, 0.0f);
        for (size_t h = 0; h < n_kv; ++h) {
          for (size_t t = 0; t < tot_t; ++t) {
            const size_t src_off = (h * tot_t + t) * hd;
            const size_t dst_row = h * slots + (plan.start_pos + t);
            dst.k_scales[dst_row] = pack_kv8_row(l.k_htd.data() + src_off, hd, dst.k_i8.data() + dst_row * hd);
            dst.v_scales[dst_row] = pack_kv8_row(l.v_htd.data() + src_off, hd, dst.v_i8.data() + dst_row * hd);
          }
        }
      } else {
        dst.k_bf16.assign(n_kv * slots * hd, 0u);
        dst.v_bf16.assign(n_kv * slots * hd, 0u);
        for (size_t h = 0; h < n_kv; ++h) {
          for (size_t t = 0; t < tot_t; ++t) {
            const size_t src_off = (h * tot_t + t) * hd;
            const size_t dst_off = (h * slots + (plan.start_pos + t)) * hd;
            auto kb = narrow_f32_checked(l.k_htd.data() + src_off, hd, false);
            auto vb = narrow_f32_checked(l.v_htd.data() + src_off, hd, false);
            std::memcpy(dst.k_bf16.data() + dst_off, kb.data(), hd * sizeof(uint16_t));
            std::memcpy(dst.v_bf16.data() + dst_off, vb.data(), hd * sizeof(uint16_t));
          }
        }
      }
    }

    scrub();
    layers_ = std::move(staged);
    injected_prefix_tokens_ = end_pos;
    committed_tokens_ = end_pos;
    isolation_ = plan.isolation;
  }

  void inject_mhsp(const Qwen4MhspHydration &plan) {
    auto check_finite = [](const std::vector<float> &vals, const char *lbl) {
      for (float v : vals) {
        if (!std::isfinite(v)) throw Error(ErrorKind::Validation, std::string("non-finite ") + lbl);
      }
    };
    for (const auto &q : plan.qsa_layers) {
      check_finite(q.k_htd, "MHSP QSA K");
      check_finite(q.v_htd, "MHSP QSA V");
      check_finite(q.raw_index_tail, "MHSP QSA indexer tail");
      check_finite(q.pooled_index_keys, "MHSP QSA pooled keys");
    }
    for (const auto &g : plan.gdn_layers) {
      check_finite(g.conv_state, "MHSP GDN conv_state");
      check_finite(g.recurrent_state, "MHSP GDN recurrent_state");
    }
    check_finite(plan.ple_conv, "MHSP PLE conv");
    check_finite(plan.last_h_nextn, "MHSP last_h_nextn");
    scrub();
    mhsp_ = plan;
    injected_prefix_tokens_ = plan.n_pos;
    committed_tokens_ = plan.n_pos;
    isolation_ = plan.isolation;
  }

  void inject_chsp(const CascadeChspHydration &plan) {
    auto check_finite = [](const std::vector<float> &vals, const char *lbl) {
      for (float v : vals) {
        if (!std::isfinite(v)) throw Error(ErrorKind::Validation, std::string("non-finite ") + lbl);
      }
    };
    for (const auto &m : plan.mamba_layers) {
      check_finite(m.conv_state, "CHSP Mamba conv_state");
      check_finite(m.ssm_state, "CHSP Mamba ssm_state");
    }
    for (const auto &a : plan.attn_layers) {
      check_finite(a.k_htd, "CHSP attn K");
      check_finite(a.v_htd, "CHSP attn V");
    }
    check_finite(plan.last_hidden, "CHSP last_hidden");
    scrub();
    chsp_ = plan;
    injected_prefix_tokens_ = plan.n_pos;
    committed_tokens_ = plan.n_pos;
    isolation_ = plan.isolation;
  }

  void append_suffix_token(uint32_t logical_pos, float val) {
    if (logical_pos < injected_prefix_tokens_) {
      throw Error(ErrorKind::Validation, "attempted write inside immutable MongrelKV injected prefix");
    }
    if (logical_pos == std::numeric_limits<uint32_t>::max()) {
      throw Error(ErrorKind::Validation, "suffix logical_pos overflow");
    }
    const size_t rel = logical_pos - injected_prefix_tokens_;
    if (rel >= suffix_.size()) suffix_.resize(rel + 1u, 0.0f);
    suffix_[rel] = val;
    committed_tokens_ = std::max(committed_tokens_, logical_pos + 1u);
  }

  uint32_t rollback_to(uint32_t requested_pos) noexcept {
    const uint32_t clamped = std::min(std::max(requested_pos, injected_prefix_tokens_), committed_tokens_);
    const size_t keep = clamped - injected_prefix_tokens_;
    if (keep < suffix_.size()) {
      secure_zero_bytes(suffix_.data() + keep, (suffix_.size() - keep) * sizeof(float));
      suffix_.resize(keep);
    }
    committed_tokens_ = clamped;
    return clamped;
  }

  void scrub() noexcept {
    for (auto &l : layers_) {
      scrub_vector(l.k_bf16); scrub_vector(l.v_bf16);
      scrub_vector(l.k_i8); scrub_vector(l.v_i8);
      scrub_vector(l.k_scales); scrub_vector(l.v_scales);
      l.block_table.clear();
      l.populated_tokens = 0u;
    }
    layers_.clear();
    if (mhsp_) { mhsp_->scrub(); mhsp_.reset(); }
    if (chsp_) { chsp_->scrub(); chsp_.reset(); }
    scrub_vector(suffix_);
    injected_prefix_tokens_ = 0u;
    committed_tokens_ = 0u;
    isolation_.reset();
  }

  ~InferdPagedKvPool() { scrub(); }

  const std::vector<PagedLayer> &layers() const noexcept { return layers_; }
  const std::optional<Qwen4MhspHydration> &mhsp() const noexcept { return mhsp_; }
  const std::optional<CascadeChspHydration> &chsp() const noexcept { return chsp_; }
  uint32_t injected_prefix_tokens() const noexcept { return injected_prefix_tokens_; }
  uint32_t committed_tokens() const noexcept { return committed_tokens_; }
  const std::optional<IsolationToken> &isolation() const noexcept { return isolation_; }

private:
  std::vector<PagedLayer> layers_;
  std::optional<Qwen4MhspHydration> mhsp_;
  std::optional<CascadeChspHydration> chsp_;
  std::vector<float> suffix_;
  uint32_t injected_prefix_tokens_ = 0u;
  uint32_t committed_tokens_ = 0u;
  std::optional<IsolationToken> isolation_;
};

} // namespace inferd::mongrelkv

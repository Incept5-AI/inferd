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
#include "core/mongrelkv_accel.h"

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
  return mk_accel::sha256_hex(data, len);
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
      const int n_shared = c.has("num_kv_shared_layers") ? c["num_kv_shared_layers"].i() : 0;
      const uint16_t concrete_layers =
          (n_shared > 0 && n_shared < static_cast<int>(t.num_layers))
              ? static_cast<uint16_t>(static_cast<int>(t.num_layers) - n_shared)
              : t.num_layers;
      t.num_layers = concrete_layers;
      t.layer_kinds.reserve(concrete_layers);
      for (uint16_t lid = 0; lid < concrete_layers; ++lid) {
        const auto &lt = c["layer_types"].a[lid];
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
      const int n_shared = c.has("num_kv_shared_layers") ? c["num_kv_shared_layers"].i() : 0;
      const uint16_t concrete_layers =
          (n_shared > 0 && n_shared < static_cast<int>(t.num_layers))
              ? static_cast<uint16_t>(static_cast<int>(t.num_layers) - n_shared)
              : t.num_layers;
      t.num_layers = concrete_layers;
      t.layer_kinds.reserve(concrete_layers);
      for (uint16_t lid = 0; lid < concrete_layers; ++lid) {
        const auto &lt = c["layer_types"].a[lid];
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
  std::vector<uint16_t> out(n);
  if (!to_fp16) {
    if (!mk_accel::narrow_f32_to_bf16_into(vals, n, out.data())) {
      throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
    }
    return out;
  }
  for (size_t i = 0; i < n; ++i) {
    uint16_t bits = 0u;
    const mk_status_t st = mk_f32_to_f16_finite(vals[i], &bits);
    if (st != MK_OK) throw_mk(st, "non-finite or overflowing activation narrowing");
    out[i] = bits;
  }
  return out;
}

namespace detail {

// Zero-copy RAII owner for buffers returned by mk_read_file_confined() (avoids up-to-256 MiB deep copies).
struct MkOwnedBuf final {
  uint8_t *ptr = nullptr;
  size_t len = 0u;
  MkOwnedBuf() = default;
  MkOwnedBuf(uint8_t *p, size_t n) noexcept : ptr(p), len(n) {}
  ~MkOwnedBuf() { reset(); }
  MkOwnedBuf(const MkOwnedBuf &) = delete;
  MkOwnedBuf &operator=(const MkOwnedBuf &) = delete;
  MkOwnedBuf(MkOwnedBuf &&o) noexcept : ptr(o.ptr), len(o.len) { o.ptr = nullptr; o.len = 0u; }
  MkOwnedBuf &operator=(MkOwnedBuf &&o) noexcept {
    if (this != &o) {
      reset();
      ptr = o.ptr;
      len = o.len;
      o.ptr = nullptr;
      o.len = 0u;
    }
    return *this;
  }
  void reset() noexcept {
    if (ptr) {
      mk_free(ptr);
      ptr = nullptr;
    }
    len = 0u;
  }
  const uint8_t *data() const noexcept { return ptr; }
  size_t size() const noexcept { return len; }
  bool empty() const noexcept { return len == 0u; }
};

struct ConfinedRead final {
  MkOwnedBuf bytes;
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
      r.bytes = MkOwnedBuf(raw, len);
      r.root = canon;
      r.rel = rel;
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
  MkOwnedBuf blob;
  std::string blob_sha256;
  uint8_t blob_sha256_raw[MK_SHA256_BYTES] = {};
  bool has_blob_crc32 = false;
  uint32_t blob_crc32 = 0u;
  bool has_manifest_bytes = false;
  MkOwnedBuf manifest_bytes;
  bool has_raw_sidecar = false;
  MkOwnedBuf raw_sidecar;
  ManifestGuard manifest;
};

inline Bundle load_bundle(const Policy &policy, const PageSpec &spec) {
  auto page = read_confined_multi(policy.allowed_dirs, spec.path, MK_MAX_PAGE_BYTES, false);
  Bundle b;
  b.blob = std::move(page.bytes);
  b.has_blob_crc32 = spec.expected_crc32.has_value();
  mk_accel::parallel_hash_and_crc32(b.blob.data(), b.blob.size(), b.has_blob_crc32,
                                    b.blob_sha256_raw, b.blob_crc32);
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_accel::hex_encode(b.blob_sha256_raw, MK_SHA256_BYTES, hex);
  b.blob_sha256.assign(hex, MK_SHA256_HEX_LEN);
  const std::vector<std::filesystem::path> single{page.root};

  if (spec.manifest_path) {
    auto m = read_confined_multi(policy.allowed_dirs, *spec.manifest_path, kMaxManifestBytes, false);
    b.manifest_bytes = std::move(m.bytes);
    b.has_manifest_bytes = true;
  } else {
    const std::string c1 = page.rel + ".manifest.json";
    std::filesystem::path alt(page.rel);
    alt.replace_extension(".manifest.json");
    for (const auto &cand : {c1, alt.string()}) {
      bool ok = false;
      auto m = read_confined_multi(single, cand, kMaxManifestBytes, true, &ok);
      if (ok) {
        b.manifest_bytes = std::move(m.bytes);
        b.has_manifest_bytes = true;
        break;
      }
    }
  }
  if (spec.raw_path) {
    auto r = read_confined_multi(policy.allowed_dirs, *spec.raw_path, MK_MAX_PAGE_BYTES, false);
    b.raw_sidecar = std::move(r.bytes);
    b.has_raw_sidecar = true;
  } else if (b.has_manifest_bytes) {
    const std::string r1 = page.rel + ".raw";
    std::filesystem::path alt(page.rel);
    alt.replace_extension(".raw");
    for (const auto &cand : {r1, alt.string()}) {
      bool ok = false;
      auto r = read_confined_multi(single, cand, MK_MAX_PAGE_BYTES, true, &ok);
      if (ok) {
        b.raw_sidecar = std::move(r.bytes);
        b.has_raw_sidecar = true;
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

inline bool decode_mk_str_hex32(const mk_str_t &s, uint8_t out[MK_SHA256_BYTES]) noexcept {
  if (!s.ptr) return false;
  size_t lo = 0u, hi = s.len;
  while (lo < hi && (s.ptr[lo] == ' ' || s.ptr[lo] == '\t' || s.ptr[lo] == '\r' || s.ptr[lo] == '\n')) ++lo;
  while (hi > lo && (s.ptr[hi - 1u] == ' ' || s.ptr[hi - 1u] == '\t' || s.ptr[hi - 1u] == '\r' || s.ptr[hi - 1u] == '\n')) --hi;
  if (hi - lo != MK_SHA256_HEX_LEN) return false;
  char buf[MK_SHA256_HEX_LEN + 1u];
  std::memcpy(buf, s.ptr + lo, MK_SHA256_HEX_LEN);
  buf[MK_SHA256_HEX_LEN] = '\0';
  return mk_hex_decode_32(buf, out) == MK_OK;
}

inline bool decode_cstr_hex32_trimmed(const char *s, uint8_t out[MK_SHA256_BYTES]) noexcept {
  if (!s) return false;
  mk_str_t tmp{const_cast<char *>(s), std::strlen(s)};
  return decode_mk_str_hex32(tmp, out);
}

inline bool str_ct_eq_cstr(const mk_str_t &s, const char *lit) noexcept {
  if (!s.ptr || !lit) return false;
  const size_t n = std::strlen(lit);
  return s.len == n && mk_ct_eq(s.ptr, lit, n) != 0;
}

inline mk_status_t wire_err_to_mk(int w) noexcept {
  switch (w) {
  case mk_accel::kWireOk: return MK_OK;
  case mk_accel::kWireNonFinite: return MK_ERR_NON_FINITE;
  case mk_accel::kWireBadQuant: return MK_ERR_BAD_QUANT;
  default: return MK_ERR_BAD_HEADER;
  }
}

// Hardware-accelerated 1:1 equivalent of v1.0.0 mk_verify_manifest_bundle() that reuses single-pass
// SHA-256 / CRC32 and delegates JSON schema parsing & canonical HMAC signing directly to <mongrelkv.h>.
inline mk_status_t verify_manifest_bundle_fast(
    const uint8_t *page_bytes, size_t page_len,
    const uint8_t page_sha256[MK_SHA256_BYTES],
    bool have_page_crc32, uint32_t page_crc32,
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *raw_bytes, size_t raw_len, int has_raw_sidecar,
    const mk_bundle_policy_t *policy, mk_manifest_t *out_manifest) {
  if (out_manifest) std::memset(out_manifest, 0, sizeof(*out_manifest));
  if (!page_bytes || !policy) return MK_ERR_INVALID_ARG;
  if (has_raw_sidecar && !raw_bytes && raw_len > 0u) return MK_ERR_INVALID_ARG;

  if (policy->check_crc32) {
    const uint32_t act_crc = have_page_crc32 ? page_crc32 : mk_accel::crc32(page_bytes, page_len);
    if (act_crc != policy->expected_crc32) return MK_ERR_CRC_MISMATCH;
  }
  if (policy->expected_page_sha256) {
    uint8_t exp_d[MK_SHA256_BYTES];
    if (!decode_cstr_hex32_trimmed(policy->expected_page_sha256, exp_d)) return MK_ERR_DIGEST_MISMATCH;
    if (!mk_ct_eq(page_sha256, exp_d, MK_SHA256_BYTES)) return MK_ERR_DIGEST_MISMATCH;
  }

  mk_hybrid_envelope_t hyb_env{};
  bool have_hyb_env = false;
  if (policy->is_hybrid_page) {
    const mk_status_t st = mk_hybrid_envelope_decode(page_bytes, page_len, &hyb_env);
    if (st != MK_OK) return st;
    have_hyb_env = true;
    auto chk_env = [](const uint8_t act[MK_FINGERPRINT_BYTES], const char *want) -> bool {
      if (!want) return true;
      uint8_t exp_d[MK_FINGERPRINT_BYTES];
      return decode_cstr_hex32_trimmed(want, exp_d) && mk_ct_eq(act, exp_d, MK_FINGERPRINT_BYTES) != 0;
    };
    if (!chk_env(hyb_env.model_fingerprint, policy->expected_model_fingerprint) ||
        !chk_env(hyb_env.tokenizer_fingerprint, policy->expected_tokenizer_fingerprint) ||
        !chk_env(hyb_env.adapter_fingerprint, policy->expected_adapter_fingerprint) ||
        !chk_env(hyb_env.prefix_token_sha256, policy->expected_prefix_token_sha256)) {
      return MK_ERR_SECURITY;
    }
  }

  const bool need_manifest =
      policy->require_manifest != 0 || policy->hmac_key != nullptr || policy->require_checksum != 0 ||
      policy->require_system_prompt_sha256 != 0 || policy->expected_system_prompt_sha256 != nullptr ||
      policy->require_base_fingerprint != 0 || policy->expected_vo_basis_sha256 != nullptr ||
      policy->check_is_oscar_rv_folded != 0 ||
      (!have_hyb_env && (policy->expected_model_fingerprint != nullptr ||
                         policy->expected_tokenizer_fingerprint != nullptr ||
                         policy->expected_adapter_fingerprint != nullptr ||
                         policy->expected_prefix_token_sha256 != nullptr)) ||
      policy->check_principal_scope != 0 || policy->check_min_policy_generation != 0 ||
      policy->check_min_transaction_generation != 0 || policy->check_valid_ts != 0;

  if (!manifest_json || manifest_len == 0u) {
    return need_manifest ? MK_ERR_SECURITY : MK_OK;
  }

  ManifestGuard mg;
  const mk_status_t pst = mk_manifest_parse(manifest_json, manifest_len, &mg.m);
  if (pst != MK_OK) return pst;
  mg.valid = true;
  const auto &m = mg.m;

  if (m.has_enable_thinking && m.enable_thinking != 0u) return MK_ERR_SECURITY;
  if (policy->is_hybrid_page && m.has_captured_token_origin && m.captured_token_origin != 0u) return MK_ERR_SECURITY;

  if (policy->hmac_key) {
    if (policy->hmac_key_len == 0u) return MK_ERR_INVALID_ARG;
    uint8_t tag_d[MK_SHA256_BYTES], act_mac[MK_SHA256_BYTES];
    if (!m.has_manifest_hmac_hex || !decode_mk_str_hex32(m.manifest_hmac_hex, tag_d)) {
      return MK_ERR_HMAC_MISMATCH;
    }
    uint8_t *canon = nullptr;
    size_t canon_len = 0u;
    const mk_status_t cst = mk_manifest_canonical_signing_json(&m, &canon, &canon_len);
    if (cst != MK_OK) {
      mk_accel::secure_zero(tag_d, sizeof(tag_d));
      return cst;
    }
    const bool hok = mk_accel::hmac_sha256(policy->hmac_key, policy->hmac_key_len, canon, canon_len, act_mac);
    mk_free(canon);
    const bool eq = hok && mk_ct_eq(act_mac, tag_d, MK_SHA256_BYTES) != 0;
    mk_accel::secure_zero(tag_d, sizeof(tag_d));
    mk_accel::secure_zero(act_mac, sizeof(act_mac));
    if (!hok) return MK_ERR_INVALID_ARG;
    if (!eq) return MK_ERR_HMAC_MISMATCH;
  }

  const bool require_binding = (policy->require_checksum != 0) || (policy->hmac_key != nullptr);
  if (require_binding) {
    uint8_t exp_ch[MK_SHA256_BYTES], exp_cs[MK_SHA256_BYTES];
    uint8_t act_raw[MK_SHA256_BYTES], act_comb[MK_SHA256_BYTES];
    if (!decode_mk_str_hex32(m.content_hash, exp_ch) || !decode_mk_str_hex32(m.checksum, exp_cs)) {
      return MK_ERR_SECURITY;
    }
    if (!has_raw_sidecar) return MK_ERR_SECURITY;
    mk_accel::sha256(raw_bytes, raw_len, act_raw);
    if (!mk_ct_eq(act_raw, exp_ch, MK_SHA256_BYTES)) return MK_ERR_DIGEST_MISMATCH;
    if (!mk_accel::combined_page_checksum(raw_bytes, raw_len, page_bytes, page_len, act_comb) ||
        !mk_ct_eq(act_comb, exp_cs, MK_SHA256_BYTES)) {
      return MK_ERR_DIGEST_MISMATCH;
    }
  } else if (m.content_hash.len > 0u || m.checksum.len > 0u) {
    uint8_t exp_d[MK_SHA256_BYTES], act_d[MK_SHA256_BYTES];
    if (!has_raw_sidecar) return MK_ERR_SECURITY;
    if (m.content_hash.len > 0u) {
      if (!decode_mk_str_hex32(m.content_hash, exp_d)) return MK_ERR_DIGEST_MISMATCH;
      mk_accel::sha256(raw_bytes, raw_len, act_d);
      if (!mk_ct_eq(act_d, exp_d, MK_SHA256_BYTES)) return MK_ERR_DIGEST_MISMATCH;
    }
    if (m.checksum.len > 0u) {
      if (!decode_mk_str_hex32(m.checksum, exp_d)) return MK_ERR_DIGEST_MISMATCH;
      if (!mk_accel::combined_page_checksum(raw_bytes, raw_len, page_bytes, page_len, act_d) ||
          !mk_ct_eq(act_d, exp_d, MK_SHA256_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
      }
    }
  }

  if (policy->require_system_prompt_sha256 || policy->expected_system_prompt_sha256) {
    uint8_t m_d[MK_SHA256_BYTES], e_d[MK_SHA256_BYTES];
    if (!m.has_system_prompt_sha256 || !decode_mk_str_hex32(m.system_prompt_sha256, m_d)) return MK_ERR_SECURITY;
    if (policy->expected_system_prompt_sha256 &&
        (!decode_cstr_hex32_trimmed(policy->expected_system_prompt_sha256, e_d) ||
         !mk_ct_eq(m_d, e_d, MK_SHA256_BYTES))) {
      return MK_ERR_SECURITY;
    }
  }

  if (policy->require_base_fingerprint || policy->expected_vo_basis_sha256) {
    uint8_t m_d[MK_SHA256_BYTES], e_d[MK_SHA256_BYTES];
    if (!m.has_base_fingerprint || !m.base_fingerprint.has_vo_basis_sha256 ||
        !decode_mk_str_hex32(m.base_fingerprint.vo_basis_sha256, m_d)) {
      return MK_ERR_SECURITY;
    }
    if (policy->expected_vo_basis_sha256 &&
        (!decode_cstr_hex32_trimmed(policy->expected_vo_basis_sha256, e_d) ||
         !mk_ct_eq(m_d, e_d, MK_SHA256_BYTES))) {
      return MK_ERR_SECURITY;
    }
  }
  if (policy->check_is_oscar_rv_folded) {
    if (!m.has_base_fingerprint || !m.base_fingerprint.has_is_oscar_rv_folded ||
        (m.base_fingerprint.is_oscar_rv_folded != 0u) != (policy->expected_is_oscar_rv_folded != 0)) {
      return MK_ERR_SECURITY;
    }
  }

  if (have_hyb_env) {
    uint8_t m_d[MK_FINGERPRINT_BYTES];
    if (m.has_n_pos && m.n_pos != hyb_env.n_pos) return MK_ERR_SECURITY;
    if (m.has_tmax && m.tmax != hyb_env.tmax) return MK_ERR_SECURITY;
    if (m.has_family) {
      const char *exp_fam = (std::memcmp(hyb_env.magic, "MHSP", 4u) == 0) ? "qwen4" : "cascade";
      if (!str_ct_eq_cstr(m.family, exp_fam)) return MK_ERR_SECURITY;
    }
    if (m.model_fingerprint.len > 0u &&
        (!decode_mk_str_hex32(m.model_fingerprint, m_d) || !mk_ct_eq(hyb_env.model_fingerprint, m_d, MK_FINGERPRINT_BYTES))) {
      return MK_ERR_SECURITY;
    }
    if (m.tokenizer_fingerprint.len > 0u &&
        (!decode_mk_str_hex32(m.tokenizer_fingerprint, m_d) || !mk_ct_eq(hyb_env.tokenizer_fingerprint, m_d, MK_FINGERPRINT_BYTES))) {
      return MK_ERR_SECURITY;
    }
    if (m.has_adapter_fingerprint && m.adapter_fingerprint.len > 0u &&
        (!decode_mk_str_hex32(m.adapter_fingerprint, m_d) || !mk_ct_eq(hyb_env.adapter_fingerprint, m_d, MK_FINGERPRINT_BYTES))) {
      return MK_ERR_SECURITY;
    }
    if (m.has_prefix_token_sha256 &&
        (!decode_mk_str_hex32(m.prefix_token_sha256, m_d) || !mk_ct_eq(hyb_env.prefix_token_sha256, m_d, MK_FINGERPRINT_BYTES))) {
      return MK_ERR_SECURITY;
    }
  }

  if (policy->expected_model_fingerprint && !str_ct_eq_cstr(m.model_fingerprint, policy->expected_model_fingerprint)) {
    return MK_ERR_SECURITY;
  }
  if (policy->expected_tokenizer_fingerprint && !str_ct_eq_cstr(m.tokenizer_fingerprint, policy->expected_tokenizer_fingerprint)) {
    return MK_ERR_SECURITY;
  }
  if (policy->expected_adapter_fingerprint &&
      (!m.has_adapter_fingerprint || !str_ct_eq_cstr(m.adapter_fingerprint, policy->expected_adapter_fingerprint))) {
    return MK_ERR_SECURITY;
  }
  if (policy->expected_prefix_token_sha256) {
    uint8_t m_d[MK_SHA256_BYTES], e_d[MK_SHA256_BYTES];
    if (!m.has_prefix_token_sha256 || !decode_mk_str_hex32(m.prefix_token_sha256, m_d) ||
        !decode_cstr_hex32_trimmed(policy->expected_prefix_token_sha256, e_d) ||
        !mk_ct_eq(m_d, e_d, MK_SHA256_BYTES)) {
      return MK_ERR_SECURITY;
    }
  }

  if (policy->check_principal_scope &&
      (m.principal_scope[0] != policy->expected_principal_scope[0] ||
       m.principal_scope[1] != policy->expected_principal_scope[1])) {
    return MK_ERR_SECURITY;
  }
  if (policy->check_min_policy_generation && m.policy_generation < policy->min_policy_generation) {
    return MK_ERR_SECURITY;
  }
  if (policy->check_min_transaction_generation && m.transaction_generation < policy->min_transaction_generation) {
    return MK_ERR_SECURITY;
  }
  if (policy->check_valid_ts &&
      (policy->current_unix_ts < m.valid_from_ts ||
       (m.valid_to_ts > 0 && policy->current_unix_ts > m.valid_to_ts))) {
    return MK_ERR_SECURITY;
  }

  if (out_manifest) {
    *out_manifest = mg.m;
    mg.valid = false;
  }
  return MK_OK;
}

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
  if (b.has_manifest_bytes) {
    bp.check_valid_ts = 1;
    bp.current_unix_ts = static_cast<int64_t>(std::time(nullptr));
  }
  bp.is_hybrid_page = is_hybrid ? 1 : 0;

  mk_manifest_t parsed{};
  const mk_status_t st = verify_manifest_bundle_fast(
      b.blob.data(), b.blob.size(),
      b.blob_sha256_raw, b.has_blob_crc32, b.blob_crc32,
      b.has_manifest_bytes ? b.manifest_bytes.data() : nullptr,
      b.has_manifest_bytes ? b.manifest_bytes.size() : 0u,
      b.has_raw_sidecar ? b.raw_sidecar.data() : nullptr,
      b.has_raw_sidecar ? b.raw_sidecar.size() : 0u,
      b.has_raw_sidecar ? 1 : 0,
      &bp,
      b.has_manifest_bytes ? &parsed : nullptr);
  if (st != MK_OK) throw_mk(st, "manifest/bundle security verification failed");
  if (b.has_manifest_bytes) {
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
  // mk_mhsp_decode() already validated tok_hist [0, vocab) bounds and SHA256(le32(tok_hist)) == prefix_token_sha256.
  if (page.envelope.n_pos > 0u && (!page.tok_hist || page.tok_hist_len != page.envelope.n_pos)) {
    throw Error(ErrorKind::Validation, "MHSP tok_hist length disagrees with envelope n_pos");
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

    const size_t n_lay = pages[0].page.n_layers;
    plan.layers.resize(n_lay);
    mk_accel::parallel_for_throwing(n_lay, 16u, [&](size_t li) {
      const auto &meta = pages[0].page.layers[li];
      const size_t n_kv = common_heads, hd = meta.head_dim, tot_t = total_tokens;
      SparseMkkvLayer out;
      out.layer_id = meta.layer_id;
      out.head_dim = meta.head_dim;
      out.is_global = meta.is_global != 0u;
      out.k_htd.resize(n_kv * tot_t * hd);
      out.v_htd.resize(n_kv * tot_t * hd);

      size_t tw = 0u;
      for (size_t pi = 0; pi < pages.size(); ++pi) {
        const auto &pg = pages[pi].page;
        size_t match_idx = pg.n_layers;
        for (size_t k = 0; k < pg.n_layers; ++k) {
          if (pg.layers[k].layer_id == meta.layer_id) { match_idx = k; break; }
        }
        if (match_idx >= pg.n_layers) throw Error(ErrorKind::Validation, "composed MKKV layer mismatch");
        const auto &lv = pg.layers[match_idx];
        const size_t total_el = size_t{pg.n_tokens} * n_kv * hd;
        for (size_t t = 0u; t < pg.n_tokens; ++t) {
          for (size_t h = 0u; h < n_kv; ++h) {
            const size_t elem_off = (t * n_kv + h) * hd;
            const size_t dst_off = (h * tot_t + (tw + t)) * hd;
            const int wk = mk_accel::mkkv_dequant_range_to_f32(
                lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len,
                static_cast<int>(lv.quant), total_el, elem_off, hd, out.k_htd.data() + dst_off);
            if (wk != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(wk), "MKKV dequantize failed");
            const int wv = mk_accel::mkkv_dequant_range_to_f32(
                lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len,
                static_cast<int>(lv.quant), total_el, elem_off, hd, out.v_htd.data() + dst_off);
            if (wv != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(wv), "MKKV dequantize failed");
          }
        }
        if (deltas[pi] != 0 && out.is_global && target.global_rope_dim > 0u) {
          mk_rope_params_t rp{};
          rp.style = target.rope_style;
          rp.head_dim = hd;
          rp.rope_dim = target.global_rope_dim;
          rp.rope_base = target.global_rope_base;
          rp.freq_scale = 1.0;
          rp.has_k_norm_after_rope = target.has_k_norm_after_rope ? 1 : 0;
          for (size_t h = 0u; h < n_kv; ++h) {
            if (mk_status_t rst = mk_rope_rebase_keys_f32(
                    out.k_htd.data() + (h * tot_t + tw) * hd, pg.n_tokens, deltas[pi], &rp);
                rst != MK_OK) {
              throw_mk(rst, "MKKV FP64 RoPE rebasing failed");
            }
          }
        }
        tw += pg.n_tokens;
      }
      plan.layers[li] = std::move(out);
    });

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

    struct MhspWork {
      size_t row_idx = 0u;
      bool is_gdn = false;
      size_t out_idx = 0u;
    };
    std::vector<MhspWork> mwork;
    mwork.reserve(g.page.n_layer_rows);
    std::vector<bool> seen_lids(target.num_layers, false);
    uint32_t seen_qsa = 0u, seen_gdn = 0u;
    size_t qsa_out_cnt = 0u, gdn_out_cnt = 0u;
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
        mwork.push_back({i, false, qsa_out_cnt++});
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
        mwork.push_back({i, true, gdn_out_cnt++});
      } else {
        throw Error(ErrorKind::Validation, "unknown MHSP layer_type");
      }
    }
    if (seen_qsa != target.n_qsa || seen_gdn != target.n_gdn) {
      throw Error(ErrorKind::UnsupportedArchitecture,
                  "MHSP layer coverage incomplete for target QSA/GDN schedule");
    }
    plan.qsa_layers.resize(qsa_out_cnt);
    plan.gdn_layers.resize(gdn_out_cnt);
    const size_t total_kv_elems = size_t{plan.n_pos} * h.n_kv_heads * h.head_dim;
    mk_accel::parallel_for_throwing(mwork.size(), 16u, [&](size_t wi) {
      const auto &w = mwork[wi];
      const auto &l = g.page.layers[w.row_idx];
      if (!w.is_gdn) {
        Qwen4QsaLayer q;
        q.layer_id = l.row.layer_id;
        q.is_mtp = l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP;
        q.pool_stride = l.row.pool_stride;
        q.n_pool = l.row.n_pool;
        q.k_htd.resize(total_kv_elems);
        q.v_htd.resize(total_kv_elems);
        for (size_t t = 0u; t < plan.n_pos; ++t) {
          for (size_t kh = 0u; kh < h.n_kv_heads; ++kh) {
            const size_t elem_off = (t * h.n_kv_heads + kh) * h.head_dim;
            const size_t dst_off = (kh * plan.n_pos + t) * h.head_dim;
            const int wk = mk_accel::hybrid_kv_dequant_range_to_f32(
                l.k_bytes, l.kv_bytes_len, h.kv_type, total_kv_elems, elem_off, h.head_dim, q.k_htd.data() + dst_off);
            if (wk != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(wk), "MHSP K dequantize failed");
            const int wv = mk_accel::hybrid_kv_dequant_range_to_f32(
                l.v_bytes, l.kv_bytes_len, h.kv_type, total_kv_elems, elem_off, h.head_dim, q.v_htd.data() + dst_off);
            if (wv != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(wv), "MHSP V dequantize failed");
          }
        }
        if (l.indexer_ring) {
          q.raw_index_tail = extract_mhsp_raw_index_tail(l.indexer_ring, l.indexer_ring_len, plan.n_pos,
                                                         l.row.pool_stride, h.idx_hd);
          q.raw_index_tail_len = plan.n_pos % std::max(l.row.pool_stride, uint32_t{1});
        }
        if (l.indexer_pooled_keys && l.indexer_pooled_len > 0u) {
          q.pooled_index_keys.assign(l.indexer_pooled_keys, l.indexer_pooled_keys + l.indexer_pooled_len);
        }
        plan.qsa_layers[w.out_idx] = std::move(q);
      } else {
        Qwen4GdnLayer gd;
        gd.layer_id = l.row.layer_id;
        if (l.gdn_conv_state && l.gdn_conv_len > 0u) gd.conv_state.assign(l.gdn_conv_state, l.gdn_conv_state + l.gdn_conv_len);
        if (l.gdn_state && l.gdn_state_len > 0u) gd.recurrent_state.assign(l.gdn_state, l.gdn_state + l.gdn_state_len);
        plan.gdn_layers[w.out_idx] = std::move(gd);
      }
    });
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
    plan.attn_layers.resize(g.page.n_attn_layers);
    const size_t chsp_kv_elems = size_t{plan.n_pos} * h.n_kv_heads * h.head_dim;
    mk_accel::parallel_for_throwing(g.page.n_attn_layers, 16u, [&](size_t i) {
      const auto &a = g.page.attn_layers[i];
      CascadeAttnLayer out;
      out.attn_idx = i;
      out.k_htd.resize(chsp_kv_elems);
      out.v_htd.resize(chsp_kv_elems);
      for (size_t t = 0u; t < plan.n_pos; ++t) {
        for (size_t kh = 0u; kh < h.n_kv_heads; ++kh) {
          const size_t elem_off = (t * h.n_kv_heads + kh) * h.head_dim;
          const size_t dst_off = (kh * plan.n_pos + t) * h.head_dim;
          const int wk = mk_accel::hybrid_kv_dequant_range_to_f32(
              a.k_bytes, a.kv_bytes_len, h.kv_type, chsp_kv_elems, elem_off, h.head_dim, out.k_htd.data() + dst_off);
          if (wk != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(wk), "CHSP K dequantize failed");
          const int wv = mk_accel::hybrid_kv_dequant_range_to_f32(
              a.v_bytes, a.kv_bytes_len, h.kv_type, chsp_kv_elems, elem_off, h.head_dim, out.v_htd.data() + dst_off);
          if (wv != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(wv), "CHSP V dequantize failed");
        }
      }
      plan.attn_layers[i] = std::move(out);
    });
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
  float scale = 0.0f;
  if (!mk_accel::pack_kv8_row_checked(src, hd, dst, scale)) {
    throw Error(ErrorKind::Validation, "non-finite value during KV8 packing");
  }
  return scale;
}

namespace detail {

struct BlockRegMeta final {
  int spec = 0;
  bool scale = false;
  int plane = 0;
  size_t bytes = 0u;
  int scale_reg_idx = -1; // paired scale region index for data regions when specs[spec].scales
};

inline std::vector<BlockRegMeta> build_block_layout_meta(const core::CacheLayout &lay) {
  std::vector<BlockRegMeta> meta;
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
          meta.push_back({s, pass != 0, h, n, -1});
        }
      }
    }
  }
  for (size_t ri = 0u; ri < meta.size(); ++ri) {
    if (meta[ri].scale || !lay.specs[meta[ri].spec].scales) continue;
    for (size_t sj = 0u; sj < meta.size(); ++sj) {
      if (meta[sj].scale && meta[sj].spec == meta[ri].spec && meta[sj].plane == meta[ri].plane) {
        meta[ri].scale_reg_idx = static_cast<int>(sj);
        break;
      }
    }
  }
  return meta;
}

inline std::vector<char *> collect_block_ptrs(core::CacheView &view, int b,
                                              const std::vector<BlockRegMeta> &meta) {
  std::vector<char *> ptrs(meta.size(), nullptr);
  size_t idx = 0u;
  view.block_regions(b, [&](char *ptr, size_t bytes) {
    if (idx >= meta.size() || meta[idx].bytes != bytes) {
      throw Error(ErrorKind::Validation, "CacheView::block_regions disagrees with CacheLayout::walk_block");
    }
    ptrs[idx++] = ptr;
  });
  if (idx != meta.size()) {
    throw Error(ErrorKind::Validation, "CacheView::block_regions emitted fewer regions than CacheLayout");
  }
  return ptrs;
}

struct SlotReg final { int spec; size_t bytes; char *ptr; };

inline std::vector<SlotReg> collect_slot_regs(core::CacheView &view, const core::CacheLayout &lay, int s) {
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
}

} // namespace detail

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
  const auto meta = detail::build_block_layout_meta(lay);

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

    // Collect block pointers sequentially (CacheView::block_regions may not be thread-safe), then hydrate in parallel.
    std::vector<std::vector<char *>> blk_ptrs(need_blocks);
    for (size_t bi = 0u; bi < need_blocks; ++bi) {
      blk_ptrs[bi] = detail::collect_block_ptrs(view, blocks[bi], meta);
    }

    mk_accel::parallel_for_throwing(need_blocks, 16u, [&](size_t bi) {
      const auto &ptrs = blk_ptrs[bi];
      for (size_t ri = 0u; ri < meta.size(); ++ri) std::memset(ptrs[ri], 0, meta[ri].bytes);
      const uint32_t blk_start = static_cast<uint32_t>(bi * static_cast<size_t>(blk_toks));
      for (size_t ri = 0u; ri < meta.size(); ++ri) {
        const auto &r = meta[ri];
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
          if (r.scale_reg_idx < 0) throw Error(ErrorKind::Validation, "missing KV8 scale region in CacheView");
          scale_ptr = reinterpret_cast<float *>(ptrs[static_cast<size_t>(r.scale_reg_idx)]);
        }
        const std::vector<float> &vec = (cs.side == 0) ? src.k_htd : src.v_htd;
        for (int off = 0; off < blk_toks; ++off) {
          const uint32_t pos = blk_start + static_cast<uint32_t>(off);
          if (pos < plan.start_pos || pos >= end_pos) continue;
          const size_t t_rel = pos - plan.start_pos;
          const float *row = vec.data() + (size_t{static_cast<size_t>(r.plane)} * plan.total_tokens + t_rel) * src.head_dim;
          if (cs.prec == core::Precision::I8) {
            auto *dst = reinterpret_cast<int8_t *>(ptrs[ri]) + size_t{static_cast<size_t>(off)} * src.head_dim;
            scale_ptr[off] = pack_kv8_row(row, src.head_dim, dst);
          } else if (cs.prec == core::Precision::BF16) {
            auto *dst = reinterpret_cast<uint16_t *>(ptrs[ri]) + size_t{static_cast<size_t>(off)} * src.head_dim;
            if (!mk_accel::narrow_f32_to_bf16_into(row, src.head_dim, dst)) {
              throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
            }
          } else {
            throw Error(ErrorKind::UnsupportedRuntime, "unsupported KV precision in CacheView for MKKV");
          }
        }
      }
    });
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

    std::vector<std::vector<char *>> blk_ptrs(need_blocks);
    for (size_t bi = 0u; bi < need_blocks; ++bi) {
      blk_ptrs[bi] = detail::collect_block_ptrs(view, blocks[bi], meta);
    }

    mk_accel::parallel_for_throwing(need_blocks, 16u, [&](size_t bi) {
      const auto &ptrs = blk_ptrs[bi];
      for (size_t ri = 0u; ri < meta.size(); ++ri) std::memset(ptrs[ri], 0, meta[ri].bytes);
      const uint32_t blk_start = static_cast<uint32_t>(bi * static_cast<size_t>(blk_toks));

      for (size_t ri = 0u; ri < meta.size(); ++ri) {
        const auto &r = meta[ri];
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
          if (r.scale_reg_idx < 0) throw Error(ErrorKind::Validation, "missing KV8 scale region in CacheView");
          scale_ptr = reinterpret_cast<float *>(ptrs[static_cast<size_t>(r.scale_reg_idx)]);
        }
        const std::vector<float> &vec = (cs.side == 0) ? src->k_htd : src->v_htd;
        for (int off = 0; off < blk_toks; ++off) {
          const uint32_t pos = blk_start + static_cast<uint32_t>(off);
          if (pos >= plan.n_pos) break;
          const float *row = vec.data() + (size_t{static_cast<size_t>(r.plane)} * plan.n_pos + pos) * plan.head_dim;
          if (cs.prec == core::Precision::I8) {
            auto *dst = reinterpret_cast<int8_t *>(ptrs[ri]) + size_t{static_cast<size_t>(off)} * plan.head_dim;
            scale_ptr[off] = pack_kv8_row(row, plan.head_dim, dst);
          } else if (cs.prec == core::Precision::BF16) {
            auto *dst = reinterpret_cast<uint16_t *>(ptrs[ri]) + size_t{static_cast<size_t>(off)} * plan.head_dim;
            if (!mk_accel::narrow_f32_to_bf16_into(row, plan.head_dim, dst)) {
              throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
            }
          } else {
            throw Error(ErrorKind::UnsupportedRuntime, "unsupported KV precision in CacheView for MHSP");
          }
        }
      }

      if (qsa_chunks && !qsa_chunks->empty() && first_qsa_pool >= 0) {
        const size_t n_qsa_lay = qsa_chunks->size() / 2u;
        const int H = static_cast<int>(plan.n_kv_heads);
        auto find_qsa_ptr = [&](std::pair<int, size_t> ch) -> std::pair<char *, size_t> {
          const int reg_idx = ch.first;
          const int pl = reg_idx / (2 * H);
          const int side = (reg_idx / H) % 2;
          const int plane = reg_idx % H;
          const int want_pool = first_qsa_pool + pl;
          for (size_t ri = 0u; ri < meta.size(); ++ri) {
            const auto &r = meta[ri];
            if (!r.scale && lay.specs[r.spec].pool == want_pool && lay.specs[r.spec].side == side && r.plane == plane) {
              if (ch.second > r.bytes) throw Error(ErrorKind::Validation, "qsa_chunks offset exceeds region");
              return {ptrs[ri] + ch.second, r.bytes - ch.second};
            }
          }
          return {nullptr, 0u};
        };
        for (const auto &q : plan.qsa_layers) {
          if (q.is_mtp) continue;
          auto oit = qsa_ord.find(q.layer_id);
          if (oit == qsa_ord.end() || static_cast<size_t>(oit->second) >= n_qsa_lay) continue;
          const size_t qi = static_cast<size_t>(oit->second);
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
                if (!mk_accel::narrow_f32_to_bf16_into(
                        q.raw_index_tail.data() + size_t{m} * plan.idx_hd, plan.idx_hd,
                        reinterpret_cast<uint16_t *>(dst + byte_off))) {
                  throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
                }
              }
            }
          }
          if (!q.pooled_index_keys.empty() && q.n_pool > 0u && qsa_ratio > 0) {
            auto [dst, avail] = find_qsa_ptr((*qsa_chunks)[n_qsa_lay + qi]);
            if (dst) {
              const uint32_t groups_per_blk = static_cast<uint32_t>(blk_toks / qsa_ratio);
              const uint32_t grp_start = static_cast<uint32_t>(bi) * groups_per_blk;
              if (grp_start < q.n_pool) {
                const uint32_t g_cnt = std::min(groups_per_blk, q.n_pool - grp_start);
                const size_t need_bytes = size_t{g_cnt} * plan.idx_hd * 2u;
                if (need_bytes > avail) {
                  throw Error(ErrorKind::Validation, "MHSP pooled indexer keys exceed PagedIndex chunk");
                }
                if (!mk_accel::narrow_f32_to_bf16_into(
                        q.pooled_index_keys.data() + size_t{grp_start} * plan.idx_hd,
                        size_t{g_cnt} * plan.idx_hd, reinterpret_cast<uint16_t *>(dst))) {
                  throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
                }
              }
            }
          }
        }
      }
    });

    if (slot >= 0) {
      auto sregs = detail::collect_slot_regs(view, lay, slot);
      for (auto &sr : sregs) {
        std::memset(sr.ptr, 0, sr.bytes);
        const auto &cs = lay.specs[sr.spec];
        if (cs.kind == core::CacheKind::SlotFixed && cs.name == "ple") {
          if (!plan.ple_conv.empty()) {
            const size_t nb = plan.ple_conv.size() * 2u;
            if (nb > sr.bytes) throw Error(ErrorKind::Validation, "MHSP ple_conv exceeds SlotFixed ple buffer");
            if (!mk_accel::narrow_f32_to_bf16_into(
                    plan.ple_conv.data(), plan.ple_conv.size(), reinterpret_cast<uint16_t *>(sr.ptr))) {
              throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
            }
          }
        } else if (cs.kind == core::CacheKind::SlotRecurrent) {
          auto it = gdn_by_layer.find(cs.layer);
          if (it == gdn_by_layer.end()) continue;
          const Qwen4GdnLayer &gd = *it->second;
          const bool is_conv = cs.name.size() >= 5u && cs.name.compare(cs.name.size() - 5u, 5u, ".conv") == 0;
          const bool is_ssm = cs.name.size() >= 4u && cs.name.compare(cs.name.size() - 4u, 4u, ".ssm") == 0;
          if (is_conv && !gd.conv_state.empty()) {
            const size_t nb = gd.conv_state.size() * 2u;
            if (nb != sr.bytes) throw Error(ErrorKind::Validation, "MHSP GDN conv_state size disagrees with slot spec");
            if (!mk_accel::narrow_f32_to_bf16_into(
                    gd.conv_state.data(), gd.conv_state.size(), reinterpret_cast<uint16_t *>(sr.ptr))) {
              throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
            }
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

// Zero-FP32 direct wire -> CacheView live hydration path for Scheduler admission.
// Validates security, salt, geometry, and wire finiteness/canonicality BEFORE mutating any CacheView memory
// (100% atomic on error), then hydrates directly from wire bytes into CacheView in parallel across blocks.
inline void load_and_hydrate_into_cache_view(
    const Policy &policy,
    const TargetSpec &target,
    const std::vector<PageSpec> &specs,
    const std::optional<std::string> &req_sys_sha,
    const std::string &expected_salt,
    core::CacheView &view,
    const std::vector<int> &blocks,
    int slot,
    const std::vector<std::pair<int, size_t>> *qsa_chunks,
    int qsa_ratio,
    int &out_end_pos,
    std::vector<int> &out_prefix_tokens) {
  if (!policy.enabled()) {
    throw Error(ErrorKind::Disabled, "MongrelKV page loading is disabled; set INFERD_MONGREL_KV_DIR");
  }
  if (specs.empty() || specs.size() > policy.max_pages_per_request) {
    throw Error(ErrorKind::InvalidRequest, "MongrelKV page count outside [1, max_pages_per_request]");
  }
  auto ct_eq_salt = [](const std::string &a, const std::string &b) {
    return a.size() == b.size() && mk_ct_eq(a.data(), b.data(), a.size()) != 0;
  };

  auto first = detail::load_bundle(policy, specs[0]);
  const mk_format_t fmt = mk_detect_format(first.blob.data(), first.blob.size());
  const core::CacheLayout &lay = view.layout();
  const int blk_toks = lay.page_tokens > 0 ? lay.page_tokens : KV_BLOCK;
  const auto meta = detail::build_block_layout_meta(lay);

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
    for (size_t i = 1u; i < specs.size(); ++i) {
      auto nxt = detail::load_bundle(policy, specs[i]);
      if (mk_detect_format(nxt.blob.data(), nxt.blob.size()) != MK_FORMAT_MKKV) {
        throw Error(ErrorKind::InvalidRequest, "cannot mix non-MKKV pages in mongrel_kv_pages");
      }
      bundles.push_back(std::move(nxt));
    }

    const auto &tenant = specs[0].tenant_id;
    std::vector<detail::MkkvGuard> pages;
    std::vector<int64_t> deltas;
    std::vector<uint32_t> page_starts;
    uint32_t start_pos = 0u, cursor = 0u, total_tokens = 0u;
    mk_mkkv_scope_t common_scope = MK_SCOPE_FA_5_11_17_23;
    uint16_t common_heads = 0u;
    std::vector<uint16_t> common_layer_ids;
    std::vector<uint16_t> unpop_swa;

    for (size_t i = 0u; i < specs.size(); ++i) {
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
      for (uint16_t li = 0u; li < g.page.n_layers; ++li) {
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
      for (uint16_t lid = 0u; lid < target.num_layers; ++lid) {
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
        for (uint16_t lid = 0u; lid < target.num_layers; ++lid) {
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
      page_starts.push_back(total_tokens);
      cursor += g.page.n_tokens;
      total_tokens += g.page.n_tokens;
      if (cursor > policy.max_total_tokens || cursor > target.max_context_tokens) {
        throw Error(ErrorKind::Validation, "MKKV composed end position exceeds context limit");
      }
      pages.push_back(std::move(g));
      deltas.push_back(delta);
    }

    if (start_pos != 0u) {
      throw Error(ErrorKind::Validation, "live scheduler admission requires pos_offset == 0");
    }
    if (!unpop_swa.empty()) {
      throw Error(ErrorKind::UnsupportedRuntime,
                  "Metal PagedWindow attention does not yet mask unpopulated SWA prefix slots (full-layer MKKV or CUDA GL required)");
    }

    std::vector<std::string> shas;
    shas.reserve(bundles.size());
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
    const auto iso = compute_isolation_token(tenant, shas, eff_sys, eff_fp, start_pos);
    if (!ct_eq_salt(iso.isolation_key, expected_salt)) {
      throw Error(ErrorKind::Security, "isolation salt mismatch between frontend and engine");
    }

    const size_t need_blocks = (static_cast<size_t>(total_tokens) + static_cast<size_t>(blk_toks) - 1u) /
                               static_cast<size_t>(blk_toks);
    if (blocks.size() < need_blocks) {
      throw Error(ErrorKind::Validation, "insufficient allocated KV blocks for MKKV hydration");
    }

    // Build per-(page, layer_id) index map + validate ALL wire tensors & CacheView shapes BEFORE mutating CacheView!
    const size_t n_lay = pages[0].page.n_layers;
    std::unordered_map<int, size_t> lay_ord_by_id;
    lay_ord_by_id.reserve(n_lay);
    std::vector<std::vector<const mk_mkkv_layer_view_t *>> page_lv(pages.size(), std::vector<const mk_mkkv_layer_view_t *>(n_lay, nullptr));
    for (size_t li = 0u; li < n_lay; ++li) {
      const uint16_t lid = pages[0].page.layers[li].layer_id;
      lay_ord_by_id[lid] = li;
      for (size_t pi = 0u; pi < pages.size(); ++pi) {
        const auto &pg = pages[pi].page;
        for (size_t k = 0u; k < pg.n_layers; ++k) {
          if (pg.layers[k].layer_id == lid) { page_lv[pi][li] = &pg.layers[k]; break; }
        }
        if (!page_lv[pi][li]) throw Error(ErrorKind::Validation, "composed MKKV layer mismatch");
      }
    }
    for (size_t ri = 0u; ri < meta.size(); ++ri) {
      const auto &r = meta[ri];
      if (r.scale) continue;
      const auto &cs = lay.specs[r.spec];
      if (cs.kind != core::CacheKind::PagedKV && cs.kind != core::CacheKind::PagedWindow) continue;
      auto it = lay_ord_by_id.find(cs.layer);
      if (it == lay_ord_by_id.end()) continue;
      const auto *lv0 = page_lv[0][it->second];
      if (cs.row_elems != lv0->head_dim || r.plane >= common_heads) {
        throw Error(ErrorKind::UnsupportedArchitecture, "CacheView layer shape disagrees with MKKV layer");
      }
      if (cs.scales && r.scale_reg_idx < 0) {
        throw Error(ErrorKind::Validation, "missing KV8 scale region in CacheView");
      }
      if (cs.prec != core::Precision::I8 && cs.prec != core::Precision::BF16) {
        throw Error(ErrorKind::UnsupportedRuntime, "unsupported KV precision in CacheView for MKKV");
      }
    }
    // Parallel zero-allocation wire finiteness & canonicality gate (keeps CacheView 100% atomic on corrupt payloads!).
    mk_accel::parallel_for_throwing(pages.size() * n_lay, 16u, [&](size_t idx) {
      const size_t pi = idx / n_lay;
      const size_t li = idx % n_lay;
      const auto &pg = pages[pi].page;
      const auto &lv = *page_lv[pi][li];
      const size_t nel = static_cast<size_t>(pg.n_tokens) * common_heads * lv.head_dim;
      const int wk = mk_accel::mkkv_validate_tensor_wire(
          lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len, static_cast<int>(lv.quant), nel);
      if (wk != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(wk), "MKKV K wire validation failed");
      const int wv = mk_accel::mkkv_validate_tensor_wire(
          lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len, static_cast<int>(lv.quant), nel);
      if (wv != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(wv), "MKKV V wire validation failed");
    });

    std::vector<std::vector<char *>> blk_ptrs(need_blocks);
    for (size_t bi = 0u; bi < need_blocks; ++bi) {
      blk_ptrs[bi] = detail::collect_block_ptrs(view, blocks[bi], meta);
    }

    // Parallel direct wire -> CacheView hydration (zero full-layer FP32 buffers!).
    mk_accel::parallel_for_throwing(need_blocks, 16u, [&](size_t bi) {
      const auto &ptrs = blk_ptrs[bi];
      for (size_t ri = 0u; ri < meta.size(); ++ri) std::memset(ptrs[ri], 0, meta[ri].bytes);
      const uint32_t blk_start = static_cast<uint32_t>(bi * static_cast<size_t>(blk_toks));
      std::vector<float> row_scratch;

      for (size_t ri = 0u; ri < meta.size(); ++ri) {
        const auto &r = meta[ri];
        if (r.scale) continue;
        const auto &cs = lay.specs[r.spec];
        if (cs.kind != core::CacheKind::PagedKV && cs.kind != core::CacheKind::PagedWindow) continue;
        auto it = lay_ord_by_id.find(cs.layer);
        if (it == lay_ord_by_id.end()) continue;
        const size_t li = it->second;
        const size_t hd = page_lv[0][li]->head_dim;
        const bool is_glob = page_lv[0][li]->is_global != 0u;
        const bool is_k = (cs.side == 0);
        float *scale_ptr = cs.scales ? reinterpret_cast<float *>(ptrs[static_cast<size_t>(r.scale_reg_idx)]) : nullptr;

        for (int off = 0; off < blk_toks; ++off) {
          const uint32_t pos = blk_start + static_cast<uint32_t>(off);
          if (pos >= total_tokens) break;
          // Find owning page (typically 1 page; binary search for multi-page).
          size_t pi = 0u;
          if (pages.size() > 1u) {
            auto up = std::upper_bound(page_starts.begin(), page_starts.end(), pos);
            pi = static_cast<size_t>(std::distance(page_starts.begin(), up) - 1);
          }
          const auto &pg = pages[pi].page;
          const auto &lv = *page_lv[pi][li];
          const uint32_t local_t = pos - page_starts[pi];
          const size_t total_el = static_cast<size_t>(pg.n_tokens) * common_heads * hd;
          const size_t elem_off = (static_cast<size_t>(local_t) * common_heads + static_cast<size_t>(r.plane)) * hd;
          const uint8_t *src_d = is_k ? lv.k_data : lv.v_data;
          const size_t src_dl = is_k ? lv.k_data_len : lv.v_data_len;
          const uint8_t *src_s = is_k ? lv.k_scales_f16 : lv.v_scales_f16;
          const size_t src_sl = is_k ? lv.k_scales_len : lv.v_scales_len;
          const bool need_rope = is_k && deltas[pi] != 0 && is_glob && target.global_rope_dim > 0u;

          if (cs.prec == core::Precision::BF16 && !need_rope) {
            auto *dst = reinterpret_cast<uint16_t *>(ptrs[ri]) + static_cast<size_t>(off) * hd;
            const int w = mk_accel::mkkv_dequant_range_to_bf16(
                src_d, src_dl, src_s, src_sl, static_cast<int>(lv.quant), total_el, elem_off, hd, dst);
            if (w != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(w), "MKKV direct BF16 dequantize failed");
          } else {
            if (row_scratch.size() < hd) row_scratch.resize(hd);
            const int w = mk_accel::mkkv_dequant_range_to_f32(
                src_d, src_dl, src_s, src_sl, static_cast<int>(lv.quant), total_el, elem_off, hd, row_scratch.data());
            if (w != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(w), "MKKV row dequantize failed");
            if (need_rope) {
              mk_rope_params_t rp{};
              rp.style = target.rope_style;
              rp.head_dim = hd;
              rp.rope_dim = target.global_rope_dim;
              rp.rope_base = target.global_rope_base;
              rp.freq_scale = 1.0;
              rp.has_k_norm_after_rope = target.has_k_norm_after_rope ? 1 : 0;
              if (mk_status_t rst = mk_rope_rebase_keys_f32(row_scratch.data(), 1u, deltas[pi], &rp); rst != MK_OK) {
                throw_mk(rst, "MKKV FP64 RoPE rebasing failed");
              }
            }
            if (cs.prec == core::Precision::I8) {
              auto *dst = reinterpret_cast<int8_t *>(ptrs[ri]) + static_cast<size_t>(off) * hd;
              scale_ptr[off] = pack_kv8_row(row_scratch.data(), hd, dst);
            } else {
              auto *dst = reinterpret_cast<uint16_t *>(ptrs[ri]) + static_cast<size_t>(off) * hd;
              if (!mk_accel::narrow_f32_to_bf16_into(row_scratch.data(), hd, dst)) {
                throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
              }
            }
          }
        }
      }
    });

    out_end_pos = static_cast<int>(total_tokens);
    out_prefix_tokens.assign(static_cast<size_t>(out_end_pos), 0);
    return;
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
    const uint32_t n_pos = g.page.envelope.n_pos;
    if (n_pos > target.max_context_tokens || n_pos > policy.max_total_tokens) {
      throw Error(ErrorKind::Validation, "MHSP n_pos exceeds context limit");
    }

    std::unordered_map<int, const mk_mhsp_layer_t *> qsa_by_layer, gdn_by_layer;
    const mk_mhsp_layer_t *mtp_layer = nullptr;
    std::vector<bool> seen_lids(target.num_layers, false);
    uint32_t seen_qsa = 0u, seen_gdn = 0u;
    bool seen_mtp = false;
    for (size_t i = 0u; i < g.page.n_layer_rows; ++i) {
      const auto &l = g.page.layers[i];
      if (l.row.layer_type == MK_MHSP_LAYER_TYPE_QSA || l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
        const bool is_mtp = l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP;
        if (is_mtp) {
          if (h.has_mtp == 0u) throw Error(ErrorKind::Validation, "MHSP MTP layer row present while has_mtp == 0");
          if (seen_mtp) throw Error(ErrorKind::Validation, "duplicate MTP layer row in MHSP page");
          seen_mtp = true;
          mtp_layer = &l;
        } else {
          if (l.row.layer_id >= target.layer_kinds.size() || target.layer_kinds[l.row.layer_id] != LayerKind::Qsa) {
            throw Error(ErrorKind::UnsupportedArchitecture, "MHSP QSA layer_id disagrees with target schedule");
          }
          if (seen_lids[l.row.layer_id]) throw Error(ErrorKind::Validation, "duplicate layer_id in MHSP page");
          seen_lids[l.row.layer_id] = true;
          ++seen_qsa;
          if ((l.row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u && l.row.pool_stride != target.idx_kpool) {
            throw Error(ErrorKind::UnsupportedArchitecture, "MHSP QSA pool_stride disagrees with target idx_kpool");
          }
          qsa_by_layer[l.row.layer_id] = &l;
        }
        if (!l.k_bytes || !l.v_bytes) throw Error(ErrorKind::Validation, "MHSP QSA missing K/V");
        if (!is_mtp && (n_pos > 0u || l.row.n_pool > 0u) && !l.indexer_ring) {
          throw Error(ErrorKind::Validation, "MHSP QSA missing required indexer ring");
        }
        if (l.indexer_ring && l.indexer_ring_len != MK_MHSP_INDEXER_RING_ENTRIES * size_t{h.idx_hd}) {
          throw Error(ErrorKind::Validation, "MHSP indexer ring length disagrees with 64 * idx_hd");
        }
      } else if (l.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
        if (l.row.layer_id >= target.layer_kinds.size() || target.layer_kinds[l.row.layer_id] != LayerKind::Gdn) {
          throw Error(ErrorKind::UnsupportedArchitecture, "MHSP GDN layer_id disagrees with target schedule");
        }
        if (seen_lids[l.row.layer_id]) throw Error(ErrorKind::Validation, "duplicate layer_id in MHSP page");
        seen_lids[l.row.layer_id] = true;
        ++seen_gdn;
        if (n_pos > 0u && (!l.gdn_conv_state || !l.gdn_state)) {
          throw Error(ErrorKind::Validation, "MHSP GDN missing required conv_state or recurrent_state");
        }
        gdn_by_layer[l.row.layer_id] = &l;
      } else {
        throw Error(ErrorKind::Validation, "unknown MHSP layer_type");
      }
    }
    if (seen_qsa != target.n_qsa || seen_gdn != target.n_gdn) {
      throw Error(ErrorKind::UnsupportedArchitecture, "MHSP layer coverage incomplete for target QSA/GDN schedule");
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
    const auto iso = compute_isolation_token(specs[0].tenant_id, {first.blob_sha256}, eff_sys, eff_fp, 0u);
    if (!ct_eq_salt(iso.isolation_key, expected_salt)) {
      throw Error(ErrorKind::Security, "isolation salt mismatch between frontend and engine");
    }

    const size_t need_blocks = (static_cast<size_t>(n_pos) + static_cast<size_t>(blk_toks) - 1u) /
                               static_cast<size_t>(blk_toks);
    if (blocks.size() < need_blocks) {
      throw Error(ErrorKind::Validation, "insufficient allocated KV blocks for MHSP hydration");
    }

    std::unordered_map<int, int> qsa_ord;
    int ord = 0;
    for (uint16_t lid = 0u; lid < target.layer_kinds.size(); ++lid) {
      if (target.layer_kinds[lid] == LayerKind::Qsa) qsa_ord[lid] = ord++;
    }
    int first_qsa_pool = -1;
    for (const auto &cs : lay.specs) {
      if (cs.kind == core::CacheKind::PagedIndex && (first_qsa_pool < 0 || cs.pool < first_qsa_pool)) {
        first_qsa_pool = cs.pool;
      }
    }

    // Collect block pointers sequentially, then hydrate directly from MHSP wire bytes in parallel!
    std::vector<std::vector<char *>> blk_ptrs(need_blocks);
    for (size_t bi = 0u; bi < need_blocks; ++bi) {
      blk_ptrs[bi] = detail::collect_block_ptrs(view, blocks[bi], meta);
    }
    const size_t total_kv_elems = static_cast<size_t>(n_pos) * h.n_kv_heads * h.head_dim;

    mk_accel::parallel_for_throwing(need_blocks, 16u, [&](size_t bi) {
      const auto &ptrs = blk_ptrs[bi];
      for (size_t ri = 0u; ri < meta.size(); ++ri) std::memset(ptrs[ri], 0, meta[ri].bytes);
      const uint32_t blk_start = static_cast<uint32_t>(bi * static_cast<size_t>(blk_toks));
      std::vector<float> row_scratch;

      for (size_t ri = 0u; ri < meta.size(); ++ri) {
        const auto &r = meta[ri];
        if (r.scale) continue;
        const auto &cs = lay.specs[r.spec];
        if (cs.kind != core::CacheKind::PagedKV) continue;
        const mk_mhsp_layer_t *src = nullptr;
        if (cs.layer >= 0) {
          auto it = qsa_by_layer.find(cs.layer);
          if (it != qsa_by_layer.end()) src = it->second;
        } else if ((cs.name == "mtp.k" || cs.name == "mtp.v") && mtp_layer) {
          src = mtp_layer;
        }
        if (!src) continue;
        float *scale_ptr = nullptr;
        if (cs.scales) {
          if (r.scale_reg_idx < 0) throw Error(ErrorKind::Validation, "missing KV8 scale region in CacheView");
          scale_ptr = reinterpret_cast<float *>(ptrs[static_cast<size_t>(r.scale_reg_idx)]);
        }
        const uint8_t *kv_wire = (cs.side == 0) ? src->k_bytes : src->v_bytes;
        for (int off = 0; off < blk_toks; ++off) {
          const uint32_t pos = blk_start + static_cast<uint32_t>(off);
          if (pos >= n_pos) break;
          const size_t elem_off = (static_cast<size_t>(pos) * h.n_kv_heads + static_cast<size_t>(r.plane)) * h.head_dim;
          if (cs.prec == core::Precision::BF16) {
            auto *dst = reinterpret_cast<uint16_t *>(ptrs[ri]) + static_cast<size_t>(off) * h.head_dim;
            const int w = mk_accel::hybrid_kv_dequant_range_to_bf16(
                kv_wire, src->kv_bytes_len, h.kv_type, total_kv_elems, elem_off, h.head_dim, dst);
            if (w != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(w), "MHSP direct BF16 dequantize failed");
          } else if (cs.prec == core::Precision::I8) {
            if (row_scratch.size() < h.head_dim) row_scratch.resize(h.head_dim);
            const int w = mk_accel::hybrid_kv_dequant_range_to_f32(
                kv_wire, src->kv_bytes_len, h.kv_type, total_kv_elems, elem_off, h.head_dim, row_scratch.data());
            if (w != mk_accel::kWireOk) throw_mk(detail::wire_err_to_mk(w), "MHSP row dequantize failed");
            auto *dst = reinterpret_cast<int8_t *>(ptrs[ri]) + static_cast<size_t>(off) * h.head_dim;
            scale_ptr[off] = pack_kv8_row(row_scratch.data(), h.head_dim, dst);
          } else {
            throw Error(ErrorKind::UnsupportedRuntime, "unsupported KV precision in CacheView for MHSP");
          }
        }
      }

      if (qsa_chunks && !qsa_chunks->empty() && first_qsa_pool >= 0) {
        const size_t n_qsa_lay = qsa_chunks->size() / 2u;
        const int H = static_cast<int>(h.n_kv_heads);
        auto find_qsa_ptr = [&](std::pair<int, size_t> ch) -> std::pair<char *, size_t> {
          const int reg_idx = ch.first;
          const int pl = reg_idx / (2 * H);
          const int side = (reg_idx / H) % 2;
          const int plane = reg_idx % H;
          const int want_pool = first_qsa_pool + pl;
          for (size_t ri = 0u; ri < meta.size(); ++ri) {
            const auto &r = meta[ri];
            if (!r.scale && lay.specs[r.spec].pool == want_pool && lay.specs[r.spec].side == side && r.plane == plane) {
              if (ch.second > r.bytes) throw Error(ErrorKind::Validation, "qsa_chunks offset exceeds region");
              return {ptrs[ri] + ch.second, r.bytes - ch.second};
            }
          }
          return {nullptr, 0u};
        };
        for (const auto &[lid, lp] : qsa_by_layer) {
          auto oit = qsa_ord.find(lid);
          if (oit == qsa_ord.end() || static_cast<size_t>(oit->second) >= n_qsa_lay) continue;
          const size_t qi = static_cast<size_t>(oit->second);
          if (lp->indexer_ring && lp->row.pool_stride > 0u) {
            const uint32_t rem = n_pos % lp->row.pool_stride;
            if (rem > 0u) {
              auto [dst, avail] = find_qsa_ptr((*qsa_chunks)[qi]);
              if (dst) {
                const uint32_t tail_base = n_pos - rem;
                for (uint32_t m = 0u; m < rem; ++m) {
                  const uint32_t pos = tail_base + m;
                  if (pos < blk_start || pos >= blk_start + static_cast<uint32_t>(blk_toks)) continue;
                  const size_t byte_off = size_t{pos - blk_start} * h.idx_hd * 2u;
                  if (byte_off + size_t{h.idx_hd} * 2u > avail) {
                    throw Error(ErrorKind::Validation, "MHSP raw indexer tail exceeds PagedIndex chunk");
                  }
                  const size_t rslot = pos & (MK_MHSP_INDEXER_RING_ENTRIES - 1u);
                  if (!mk_accel::narrow_f32_to_bf16_into(
                          lp->indexer_ring + rslot * h.idx_hd, h.idx_hd,
                          reinterpret_cast<uint16_t *>(dst + byte_off))) {
                    throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
                  }
                }
              }
            }
          }
          if (lp->indexer_pooled_keys && lp->row.n_pool > 0u && qsa_ratio > 0) {
            auto [dst, avail] = find_qsa_ptr((*qsa_chunks)[n_qsa_lay + qi]);
            if (dst) {
              const uint32_t groups_per_blk = static_cast<uint32_t>(blk_toks / qsa_ratio);
              const uint32_t grp_start = static_cast<uint32_t>(bi) * groups_per_blk;
              if (grp_start < lp->row.n_pool) {
                const uint32_t g_cnt = std::min(groups_per_blk, lp->row.n_pool - grp_start);
                const size_t need_bytes = size_t{g_cnt} * h.idx_hd * 2u;
                if (need_bytes > avail) {
                  throw Error(ErrorKind::Validation, "MHSP pooled indexer keys exceed PagedIndex chunk");
                }
                if (!mk_accel::narrow_f32_to_bf16_into(
                        lp->indexer_pooled_keys + size_t{grp_start} * h.idx_hd,
                        size_t{g_cnt} * h.idx_hd, reinterpret_cast<uint16_t *>(dst))) {
                  throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
                }
              }
            }
          }
        }
      }
    });

    if (slot >= 0) {
      auto sregs = detail::collect_slot_regs(view, lay, slot);
      for (auto &sr : sregs) {
        std::memset(sr.ptr, 0, sr.bytes);
        const auto &cs = lay.specs[sr.spec];
        if (cs.kind == core::CacheKind::SlotFixed && cs.name == "ple") {
          if (g.page.ple_conv && g.page.ple_conv_len > 0u) {
            const size_t nb = g.page.ple_conv_len * 2u;
            if (nb > sr.bytes) throw Error(ErrorKind::Validation, "MHSP ple_conv exceeds SlotFixed ple buffer");
            if (!mk_accel::narrow_f32_to_bf16_into(
                    g.page.ple_conv, g.page.ple_conv_len, reinterpret_cast<uint16_t *>(sr.ptr))) {
              throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
            }
          }
        } else if (cs.kind == core::CacheKind::SlotRecurrent) {
          auto it = gdn_by_layer.find(cs.layer);
          if (it == gdn_by_layer.end()) continue;
          const mk_mhsp_layer_t &gd = *it->second;
          const bool is_conv = cs.name.size() >= 5u && cs.name.compare(cs.name.size() - 5u, 5u, ".conv") == 0;
          const bool is_ssm = cs.name.size() >= 4u && cs.name.compare(cs.name.size() - 4u, 4u, ".ssm") == 0;
          if (is_conv && gd.gdn_conv_state && gd.gdn_conv_len > 0u) {
            const size_t nb = gd.gdn_conv_len * 2u;
            if (nb != sr.bytes) throw Error(ErrorKind::Validation, "MHSP GDN conv_state size disagrees with slot spec");
            if (!mk_accel::narrow_f32_to_bf16_into(
                    gd.gdn_conv_state, gd.gdn_conv_len, reinterpret_cast<uint16_t *>(sr.ptr))) {
              throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
            }
          } else if (is_ssm && gd.gdn_state && gd.gdn_state_len > 0u) {
            const size_t nb = gd.gdn_state_len * sizeof(float);
            if (nb != sr.bytes) {
              throw Error(ErrorKind::UnsupportedRuntime,
                          "MHSP GDN FP32 recurrent_state bytes disagree with slot spec (STATE_BF16 unsupported)");
            }
            std::memcpy(sr.ptr, gd.gdn_state, nb);
          }
        }
      }
    }

    out_end_pos = static_cast<int>(n_pos);
    out_prefix_tokens.resize(static_cast<size_t>(out_end_pos), 0);
    for (size_t i = 0u; i < g.page.tok_hist_len && i < out_prefix_tokens.size(); ++i) {
      out_prefix_tokens[i] = static_cast<int>(g.page.tok_hist[i]);
    }
    return;
  }

  if (fmt == MK_FORMAT_CHSP) {
    throw Error(ErrorKind::UnsupportedArchitecture, "CHSP is unsupported");
  }
  throw Error(ErrorKind::Validation, "unrecognized MongrelKV binary page magic");
}

// Builds a live Scheduler::mongrel_kv_hydrate callback bound to Policy + TargetSpec (and optional QSA chunk table).
// Uses the zero-FP32 direct wire -> CacheView path (eliminating full-layer FP32 staging buffers & scrub overhead).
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
      load_and_hydrate_into_cache_view(
          policy, target, specs, sys_sha, seq.req.mongrel_kv_salt,
          model, seq.blocks, seq.slot, qsa_chunks.empty() ? nullptr : &qsa_chunks, qsa_ratio,
          out_end_pos, out_prefix_tokens);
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
    }
    mk_accel::parallel_for_throwing(plan.layers.size(), 16u, [&](size_t li) {
      const auto &l = plan.layers[li];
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
          const size_t src_off = h * tot_t * hd;
          const size_t dst_off = (h * slots + plan.start_pos) * hd;
          if (!mk_accel::narrow_f32_to_bf16_into(l.k_htd.data() + src_off, tot_t * hd, dst.k_bf16.data() + dst_off) ||
              !mk_accel::narrow_f32_to_bf16_into(l.v_htd.data() + src_off, tot_t * hd, dst.v_bf16.data() + dst_off)) {
            throw_mk(MK_ERR_NON_FINITE, "non-finite or overflowing activation narrowing");
          }
        }
      }
    });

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

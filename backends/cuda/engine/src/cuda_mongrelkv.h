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
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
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
#include "../../../metal/src/core/mongrelkv_accel.h"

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
  bool immutable_page_cache = false;
  bool strict_disk_reverify = false;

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
  p.immutable_page_cache = flag_on("INFERD_MONGREL_KV_IMMUTABLE_CACHE");
  p.strict_disk_reverify = flag_on("INFERD_MONGREL_KV_STRICT_DISK_REVERIFY") ||
                           flag_on("MONGRELKV_STRICT_DISK_REVERIFY");
  if (!p.enabled() &&
      (p.manifest_required() || p.strict_bolt_geometry || p.immutable_page_cache ||
       p.strict_disk_reverify || has_henv || has_hfile)) {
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

// Zero-copy RAII owner for buffers returned by mk_read_file_confined() (avoids up-to-256 MiB deep copies).
struct MkOwnedBuf {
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

inline bool effective_strict_disk_reverify(const Policy &pol) noexcept {
  return pol.strict_disk_reverify ||
         flag_on("INFERD_MONGREL_KV_STRICT_DISK_REVERIFY") ||
         flag_on("MONGRELKV_STRICT_DISK_REVERIFY");
}

struct FileStatIdentity {
  bool valid = false;
  uint64_t dev = 0u;
  uint64_t ino = 0u;
  uint64_t size = 0u;
  int64_t mtime_sec = 0;
  int64_t mtime_nsec = 0;
  int64_t ctime_sec = 0;
  int64_t ctime_nsec = 0;

  bool operator==(const FileStatIdentity &o) const noexcept {
    return valid == o.valid && dev == o.dev && ino == o.ino && size == o.size &&
           mtime_sec == o.mtime_sec && mtime_nsec == o.mtime_nsec &&
           ctime_sec == o.ctime_sec && ctime_nsec == o.ctime_nsec;
  }
  bool operator!=(const FileStatIdentity &o) const noexcept { return !(*this == o); }
};

struct BundleStatIdentity {
  FileStatIdentity page;
  bool has_manifest = false;
  FileStatIdentity manifest;
  bool has_raw = false;
  FileStatIdentity raw;

  bool operator==(const BundleStatIdentity &o) const noexcept {
    if (page != o.page) return false;
    if (has_manifest != o.has_manifest) return false;
    if (has_manifest && manifest != o.manifest) return false;
    if (has_raw != o.has_raw) return false;
    if (has_raw && raw != o.raw) return false;
    return true;
  }
  bool operator!=(const BundleStatIdentity &o) const noexcept { return !(*this == o); }
};

inline FileStatIdentity stat_to_identity(const struct stat &st) noexcept {
  FileStatIdentity id;
  id.valid = true;
  id.dev = static_cast<uint64_t>(st.st_dev);
  id.ino = static_cast<uint64_t>(st.st_ino);
  id.size = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
  id.mtime_sec = static_cast<int64_t>(st.st_mtimespec.tv_sec);
  id.mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
  id.ctime_sec = static_cast<int64_t>(st.st_ctimespec.tv_sec);
  id.ctime_nsec = static_cast<int64_t>(st.st_ctimespec.tv_nsec);
#else
  id.mtime_sec = static_cast<int64_t>(st.st_mtim.tv_sec);
  id.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
  id.ctime_sec = static_cast<int64_t>(st.st_ctim.tv_sec);
  id.ctime_nsec = static_cast<int64_t>(st.st_ctim.tv_nsec);
#endif
  return id;
}

inline mk_status_t open_confined_parent_dirfd(const std::string &allowed_dir, const std::string &req_path,
                                              int &out_dir_fd, std::string &out_leaf) noexcept {
  out_dir_fd = -1;
  out_leaf.clear();
  if (allowed_dir.empty() || req_path.empty() ||
      allowed_dir.find('\0') != std::string::npos || req_path.find('\0') != std::string::npos) {
    return MK_ERR_INVALID_ARG;
  }
  if (req_path[0] == '~' || req_path.find('\\') != std::string::npos || req_path.back() == '/') {
    return MK_ERR_SECURITY;
  }
  const int dir_flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC;
  int dir_fd = ::open(allowed_dir.c_str(), dir_flags);
  if (dir_fd < 0) {
    return (errno == ENOTDIR || errno == EACCES || errno == ELOOP) ? MK_ERR_SECURITY : MK_ERR_IO;
  }
  struct stat st{};
  if (::fstat(dir_fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
    ::close(dir_fd);
    return MK_ERR_SECURITY;
  }

  std::string_view rel;
  if (req_path[0] == '/') {
    size_t rlen = allowed_dir.size();
    while (rlen > 1u && allowed_dir[rlen - 1u] == '/') --rlen;
    if (rlen == 1u && allowed_dir[0] == '/') {
      rel = std::string_view(req_path).substr(1u);
    } else if (allowed_dir[0] == '/' && req_path.size() > rlen &&
               std::memcmp(req_path.data(), allowed_dir.data(), rlen) == 0 && req_path[rlen] == '/') {
      rel = std::string_view(req_path).substr(rlen + 1u);
    } else {
      ::close(dir_fd);
      return MK_ERR_SECURITY;
    }
    if (rel.empty()) {
      ::close(dir_fd);
      return MK_ERR_SECURITY;
    }
  } else {
    rel = req_path;
  }

  size_t pos = 0u;
  while (pos < rel.size()) {
    const size_t slash = rel.find('/', pos);
    const bool is_last = (slash == std::string_view::npos);
    const std::string_view comp = is_last ? rel.substr(pos) : rel.substr(pos, slash - pos);
    if (comp.empty() || comp.size() >= 256u || comp == "." || comp == "..") {
      ::close(dir_fd);
      return MK_ERR_SECURITY;
    }
    std::string comp_s(comp);
    if (!is_last) {
      const int next_fd = ::openat(dir_fd, comp_s.c_str(), dir_flags | O_NOFOLLOW);
      if (next_fd < 0) {
        const mk_status_t st_err = (errno == ELOOP || errno == ENOTDIR || errno == EACCES)
                                       ? MK_ERR_SECURITY
                                       : MK_ERR_IO;
        ::close(dir_fd);
        return st_err;
      }
      ::close(dir_fd);
      dir_fd = next_fd;
      pos = slash + 1u;
      if (pos >= rel.size()) {
        ::close(dir_fd);
        return MK_ERR_SECURITY;
      }
    } else {
      out_dir_fd = dir_fd;
      out_leaf = std::move(comp_s);
      return MK_OK;
    }
  }
  ::close(dir_fd);
  return MK_ERR_SECURITY;
}

inline mk_status_t stat_confined_leaf_fd(int dir_fd, const std::string &leaf, size_t max_bytes,
                                         bool optional, FileStatIdentity &out_id, bool &out_found) noexcept {
  out_id = FileStatIdentity{};
  out_found = false;
  struct stat st{};
  if (::fstatat(dir_fd, leaf.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
    if (optional && errno == ENOENT) return MK_OK;
    return (errno == ELOOP || errno == EACCES || errno == ENOTDIR) ? MK_ERR_SECURITY : MK_ERR_IO;
  }
  if (!S_ISREG(st.st_mode)) return MK_ERR_SECURITY;
  if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_bytes)) {
    return MK_ERR_SIZE_LIMIT;
  }
  out_id = stat_to_identity(st);
  out_found = true;
  return MK_OK;
}

inline mk_status_t read_confined_leaf_fd_with_id(int dir_fd, const std::string &leaf, size_t max_bytes,
                                                 bool optional, MkOwnedBuf &out_buf,
                                                 FileStatIdentity &out_stable_id, bool &out_found) noexcept {
  out_buf.reset();
  out_stable_id = FileStatIdentity{};
  out_found = false;
  const int leaf_fd = ::openat(dir_fd, leaf.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (leaf_fd < 0) {
    if (optional && errno == ENOENT) return MK_OK;
    return (errno == ELOOP || errno == EACCES || errno == EISDIR) ? MK_ERR_SECURITY : MK_ERR_IO;
  }
  struct stat st_pre{};
  if (::fstat(leaf_fd, &st_pre) != 0) {
    ::close(leaf_fd);
    return MK_ERR_IO;
  }
  if (!S_ISREG(st_pre.st_mode)) {
    ::close(leaf_fd);
    return MK_ERR_SECURITY;
  }
  if (st_pre.st_size < 0 || static_cast<uint64_t>(st_pre.st_size) > static_cast<uint64_t>(max_bytes)) {
    ::close(leaf_fd);
    return MK_ERR_SIZE_LIMIT;
  }
  const FileStatIdentity id_pre = stat_to_identity(st_pre);
  size_t cap = std::max<size_t>(64u, static_cast<size_t>(st_pre.st_size));
  uint8_t *buf = static_cast<uint8_t *>(std::malloc(cap));
  if (!buf) {
    ::close(leaf_fd);
    return MK_ERR_ALLOC;
  }
  size_t total = 0u;
  for (;;) {
    uint8_t chunk[16384];
    const ssize_t n = ::read(leaf_fd, chunk, sizeof(chunk));
    if (n < 0) {
      if (errno == EINTR) continue;
      std::free(buf);
      ::close(leaf_fd);
      return MK_ERR_IO;
    }
    if (n == 0) break;
    const size_t nu = static_cast<size_t>(n);
    if (nu > max_bytes - total) {
      std::free(buf);
      ::close(leaf_fd);
      return MK_ERR_SIZE_LIMIT;
    }
    if (total + nu > cap) {
      size_t ncap = std::min(max_bytes, std::max(cap * 2u, total + nu));
      uint8_t *nb = static_cast<uint8_t *>(std::realloc(buf, ncap));
      if (!nb) {
        std::free(buf);
        ::close(leaf_fd);
        return MK_ERR_ALLOC;
      }
      buf = nb;
      cap = ncap;
    }
    std::memcpy(buf + total, chunk, nu);
    total += nu;
  }
  struct stat st_post{};
  if (::fstat(leaf_fd, &st_post) == 0 && S_ISREG(st_post.st_mode) && st_post.st_size >= 0) {
    const FileStatIdentity id_post = stat_to_identity(st_post);
    if (id_pre == id_post && static_cast<uint64_t>(total) == id_post.size) {
      out_stable_id = id_post;
    }
  }
  ::close(leaf_fd);
  out_buf = MkOwnedBuf(buf, total);
  out_found = true;
  return MK_OK;
}

inline bool stat_confined_multi(const std::vector<std::filesystem::path> &dirs, const std::string &rel,
                                size_t max_bytes, bool opt_missing, FileStatIdentity &out_id,
                                std::filesystem::path &found_root, bool &found, std::string &err) {
  found = false;
  out_id = FileStatIdentity{};
  if (rel.empty() || rel.find('\0') != std::string::npos) { err = "invalid MongrelKV relative path"; return false; }
  mk_status_t last_st = MK_ERR_IO;
  for (const auto &d : dirs) {
    std::error_code ec;
    auto canon = std::filesystem::canonical(d, ec);
    if (ec || !std::filesystem::is_directory(canon, ec)) continue;
    int dir_fd = -1;
    std::string leaf;
    mk_status_t st = open_confined_parent_dirfd(canon.string(), rel, dir_fd, leaf);
    if (st == MK_OK) {
      st = stat_confined_leaf_fd(dir_fd, leaf, max_bytes, false, out_id, found);
      ::close(dir_fd);
      if (st == MK_OK && found) {
        found_root = canon;
        return true;
      }
    }
    if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT) {
      err = std::string("confined MongrelKV stat rejected: ") + mk_status_str(st);
      return false;
    }
    last_st = st;
  }
  if (opt_missing && last_st == MK_ERR_IO) return true;
  err = "MongrelKV file not accessible inside INFERD_MONGREL_KV_DIR: " + rel;
  return false;
}

inline bool read_confined_multi_owned_with_id(const std::vector<std::filesystem::path> &dirs, const std::string &rel,
                                              size_t max_bytes, bool opt_missing, MkOwnedBuf &out,
                                              FileStatIdentity &out_stable_id, std::filesystem::path &found_root,
                                              bool &found, std::string &err) {
  found = false;
  out.reset();
  out_stable_id = FileStatIdentity{};
  if (rel.empty() || rel.find('\0') != std::string::npos) { err = "invalid MongrelKV relative path"; return false; }
  mk_status_t last_st = MK_ERR_IO;
  for (const auto &d : dirs) {
    std::error_code ec;
    auto canon = std::filesystem::canonical(d, ec);
    if (ec || !std::filesystem::is_directory(canon, ec)) continue;
    int dir_fd = -1;
    std::string leaf;
    mk_status_t st = open_confined_parent_dirfd(canon.string(), rel, dir_fd, leaf);
    if (st == MK_OK) {
      st = read_confined_leaf_fd_with_id(dir_fd, leaf, max_bytes, false, out, out_stable_id, found);
      ::close(dir_fd);
      if (st == MK_OK && found) {
        found_root = canon;
        return true;
      }
    }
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

inline bool stat_confined_bundle_multi(const Policy &pol, const CudaMongrelKvPageSpec &sp,
                                       BundleStatIdentity &out_bid, std::string &err) {
  out_bid = BundleStatIdentity{};
  std::filesystem::path root;
  bool ok = false;
  if (!stat_confined_multi(pol.allowed_dirs, sp.path, MK_MAX_PAGE_BYTES, false, out_bid.page, root, ok, err)) {
    return false;
  }
  if (!ok || !out_bid.page.valid || out_bid.page.size == 0u) {
    err = "MongrelKV page file empty or unreadable: " + sp.path;
    return false;
  }
  std::filesystem::path dummy_root;
  const std::vector<std::filesystem::path> single{root};
  if (!sp.manifest_path.empty()) {
    if (!stat_confined_multi(pol.allowed_dirs, sp.manifest_path, kMaxManifestBytes, false, out_bid.manifest, dummy_root, out_bid.has_manifest, err)) {
      return false;
    }
  } else {
    std::filesystem::path alt(sp.path);
    alt.replace_extension(".manifest.json");
    for (const std::string &cand : {sp.path + ".manifest.json", alt.string()}) {
      if (!stat_confined_multi(single, cand, kMaxManifestBytes, true, out_bid.manifest, dummy_root, out_bid.has_manifest, err)) {
        return false;
      }
      if (out_bid.has_manifest) break;
    }
  }
  if (!sp.raw_path.empty()) {
    if (!stat_confined_multi(pol.allowed_dirs, sp.raw_path, MK_MAX_PAGE_BYTES, false, out_bid.raw, dummy_root, out_bid.has_raw, err)) {
      return false;
    }
  } else if (out_bid.has_manifest) {
    std::filesystem::path alt(sp.path);
    alt.replace_extension(".raw");
    for (const std::string &cand : {sp.path + ".raw", alt.string()}) {
      if (!stat_confined_multi(single, cand, MK_MAX_PAGE_BYTES, true, out_bid.raw, dummy_root, out_bid.has_raw, err)) {
        return false;
      }
      if (out_bid.has_raw) break;
    }
  }
  return true;
}

inline bool read_confined_multi_owned(const std::vector<std::filesystem::path> &dirs, const std::string &rel,
                                      size_t max_bytes, bool opt_missing, MkOwnedBuf &out,
                                      std::filesystem::path &found_root, bool &found, std::string &err) {
  FileStatIdentity ignored_id;
  return read_confined_multi_owned_with_id(dirs, rel, max_bytes, opt_missing, out, ignored_id, found_root, found, err);
}

inline bool read_confined_multi(const std::vector<std::filesystem::path> &dirs, const std::string &rel,
                                size_t max_bytes, bool opt_missing, std::vector<uint8_t> &out,
                                std::filesystem::path &found_root, bool &found, std::string &err) {
  MkOwnedBuf tmp;
  if (!read_confined_multi_owned(dirs, rel, max_bytes, opt_missing, tmp, found_root, found, err)) return false;
  if (found && tmp.size() > 0u) out.assign(tmp.data(), tmp.data() + tmp.size());
  else out.clear();
  return true;
}

struct VerifiedBundle {
  MkOwnedBuf blob;
  std::string sha256;
  uint8_t sha256_raw[MK_SHA256_BYTES] = {};
  uint32_t crc32 = 0u;
  bool has_manifest = false;
  mk_manifest_t manifest{};
  ~VerifiedBundle() { if (has_manifest) mk_manifest_free(&manifest); }
  VerifiedBundle() = default;
  VerifiedBundle(const VerifiedBundle &) = delete;
  VerifiedBundle &operator=(const VerifiedBundle &) = delete;
  VerifiedBundle(VerifiedBundle &&o) noexcept
      : blob(std::move(o.blob)), sha256(std::move(o.sha256)), crc32(o.crc32),
        has_manifest(o.has_manifest), manifest(o.manifest) {
    std::memcpy(sha256_raw, o.sha256_raw, MK_SHA256_BYTES);
    o.has_manifest = false;
    o.manifest = {};
  }
  VerifiedBundle &operator=(VerifiedBundle &&o) noexcept {
    if (this != &o) {
      if (has_manifest) mk_manifest_free(&manifest);
      blob = std::move(o.blob);
      sha256 = std::move(o.sha256);
      crc32 = o.crc32;
      std::memcpy(sha256_raw, o.sha256_raw, MK_SHA256_BYTES);
      has_manifest = o.has_manifest;
      manifest = o.manifest;
      o.has_manifest = false;
      o.manifest = {};
    }
    return *this;
  }
};

namespace detail {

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

// Hardware-accelerated 1:1 equivalent of v1.0.0 mk_verify_manifest_bundle() that reuses the single-pass
// SHA-256 / CRC32 computed via mk_accel (eliminating bit-by-bit CRC32 & redundant multi-pass hashing).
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

  mk_manifest_t m{};
  const mk_status_t pst = mk_manifest_parse(manifest_json, manifest_len, &m);
  if (pst != MK_OK) return pst;
  struct MFree {
    mk_manifest_t *p;
    bool keep = false;
    ~MFree() { if (!keep) mk_manifest_free(p); }
  } mg{&m};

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
    *out_manifest = m;
    mg.keep = true;
  }
  return MK_OK;
}

} // namespace detail

// Forward declaration so load_and_verify_bundle can record disk_reads telemetry.
class GpuHydratedCache;
inline GpuHydratedCache &global_gpu_hydrated_cache();
inline void record_global_disk_read() noexcept;

inline bool load_and_verify_bundle(const Policy &pol, const CudaMongrelKvPageSpec &sp, bool is_hybrid,
                                   const std::string &req_sys_sha, VerifiedBundle &out, std::string &err,
                                   BundleStatIdentity *out_stable_id = nullptr) {
  if (out_stable_id) *out_stable_id = BundleStatIdentity{};
  std::filesystem::path root;
  bool ok = false;
  FileStatIdentity page_id;
  if (!read_confined_multi_owned_with_id(pol.allowed_dirs, sp.path, MK_MAX_PAGE_BYTES, false, out.blob, page_id, root, ok, err)) return false;
  record_global_disk_read();

  uint32_t blob_crc32 = 0u;
  mk_accel::parallel_hash_and_crc32(out.blob.data(), out.blob.size(), /*compute_crc=*/true,
                                    out.sha256_raw, blob_crc32);
  out.crc32 = blob_crc32;
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_accel::hex_encode(out.sha256_raw, MK_SHA256_BYTES, hex);
  out.sha256.assign(hex, MK_SHA256_HEX_LEN);

  MkOwnedBuf mbytes, rbytes;
  FileStatIdentity m_id, r_id;
  bool has_m = false, has_r = false;
  std::filesystem::path dummy_root;
  const std::vector<std::filesystem::path> single{root};
  if (!sp.manifest_path.empty()) {
    if (!read_confined_multi_owned_with_id(pol.allowed_dirs, sp.manifest_path, kMaxManifestBytes, false, mbytes, m_id, dummy_root, has_m, err)) return false;
  } else {
    std::filesystem::path alt(sp.path);
    alt.replace_extension(".manifest.json");
    for (const std::string &cand : {sp.path + ".manifest.json", alt.string()}) {
      if (!read_confined_multi_owned_with_id(single, cand, kMaxManifestBytes, true, mbytes, m_id, dummy_root, has_m, err)) return false;
      if (has_m) break;
    }
  }
  if (!sp.raw_path.empty()) {
    if (!read_confined_multi_owned_with_id(pol.allowed_dirs, sp.raw_path, MK_MAX_PAGE_BYTES, false, rbytes, r_id, dummy_root, has_r, err)) return false;
  } else if (has_m) {
    std::filesystem::path alt(sp.path);
    alt.replace_extension(".raw");
    for (const std::string &cand : {sp.path + ".raw", alt.string()}) {
      if (!read_confined_multi_owned_with_id(single, cand, MK_MAX_PAGE_BYTES, true, rbytes, r_id, dummy_root, has_r, err)) return false;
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

  if (out.has_manifest) {
    mk_manifest_free(&out.manifest);
    out.has_manifest = false;
  }
  const mk_status_t st = detail::verify_manifest_bundle_fast(
      out.blob.data(), out.blob.size(),
      out.sha256_raw, sp.has_expected_crc32, blob_crc32,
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
  if (out_stable_id && page_id.valid && (!has_m || m_id.valid) && (!has_r || r_id.valid)) {
    out_stable_id->page = page_id;
    out_stable_id->has_manifest = has_m;
    out_stable_id->manifest = m_id;
    out_stable_id->has_raw = has_r;
    out_stable_id->raw = r_id;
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
  if (!mk_accel::narrow_f32_to_bf16_into(src, n, dst.data())) {
    err = "invalid_mongrel_kv_page: non-finite value during BF16 narrowing";
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// I7: Reusable Pinned Host Staging Slab + Bounded Tenant-Isolated GPU Hydrated Cache
// Eliminates the 40-100+ unpinned cudaMemcpyAsync H2D bounce storm and turns repeated
// verified page hydrations into pure GPU D2D copies with zero parse/dequant/H2D.
// ---------------------------------------------------------------------------

constexpr size_t kDefaultPinnedSlabMaxBytes = 64u * 1024u * 1024u;
constexpr size_t kDefaultGpuHydratedCacheBytes = 2ull * 1024ull * 1024ull * 1024ull;
constexpr size_t kDefaultGpuHydratedCacheEntries = 16u;
constexpr size_t kDefaultPathMetaCacheEntries = 1024u;

inline size_t align_up16(size_t v) noexcept { return (v + 15u) & ~size_t{15u}; }

struct GpuHydratedCacheStats {
  uint64_t hits = 0u;
  uint64_t misses = 0u;
  uint64_t evictions = 0u;
  uint64_t pinned_h2d_slabs = 0u;
  uint64_t d2d_hydrations = 0u;
  uint64_t stat_path_hits = 0u;
  uint64_t stat_path_misses = 0u;
  uint64_t stat_path_stale_evictions = 0u;
  uint64_t disk_reads = 0u;
  size_t entries = 0u;
  size_t total_bytes = 0u;
  size_t max_bytes = kDefaultGpuHydratedCacheBytes;
  size_t max_entries = kDefaultGpuHydratedCacheEntries;
  size_t path_meta_entries = 0u;
  size_t path_meta_max_entries = kDefaultPathMetaCacheEntries;
};

// Lightweight stat-verified path-metadata summary (NEVER retains raw page blobs).
struct PathMetaEntry {
  BundleStatIdentity bundle_id;
  std::string sha256;
  uint8_t sha256_raw[MK_SHA256_BYTES] = {};
  uint32_t crc32 = 0u;
  mk_format_t format = MK_FORMAT_UNKNOWN;
  bool has_manifest = false;
  bool has_captured_token_origin = false;
  uint32_t captured_token_origin = 0u;
  std::string manifest_system_prompt_sha256;
  std::string manifest_vo_basis_sha256;
  std::string manifest_prefix_token_sha256;
  int64_t valid_from_ts = 0;
  int64_t valid_to_ts = 0;
  std::string tenant_id;
  std::string page_path;
  std::string manifest_path;
  std::string raw_path;
};

enum class PathMetaLookupStatus {
  kHit,
  kStaleEvicted,
  kMiss,
};

struct PinnedSlabLease {
  uint8_t *ptr = nullptr;
  size_t size = 0u;
  bool owned_temp = false;
  std::unique_lock<std::mutex> lock;

  PinnedSlabLease() = default;
  PinnedSlabLease(const PinnedSlabLease &) = delete;
  PinnedSlabLease &operator=(const PinnedSlabLease &) = delete;
  PinnedSlabLease(PinnedSlabLease &&o) noexcept
      : ptr(o.ptr), size(o.size), owned_temp(o.owned_temp), lock(std::move(o.lock)) {
    o.ptr = nullptr;
    o.size = 0u;
    o.owned_temp = false;
  }
  PinnedSlabLease &operator=(PinnedSlabLease &&o) noexcept {
    if (this != &o) {
      release();
      ptr = o.ptr;
      size = o.size;
      owned_temp = o.owned_temp;
      lock = std::move(o.lock);
      o.ptr = nullptr;
      o.size = 0u;
      o.owned_temp = false;
    }
    return *this;
  }
  void release() noexcept {
    if (owned_temp && ptr != nullptr) {
      const cudaError_t e = cudaFreeHost(ptr);
      (void)e;
    }
    ptr = nullptr;
    size = 0u;
    owned_temp = false;
    if (lock.owns_lock()) lock.unlock();
  }
  ~PinnedSlabLease() { release(); }
};

class PinnedStagingSlab {
public:
  explicit PinnedStagingSlab(size_t retain_cap = kDefaultPinnedSlabMaxBytes) noexcept
      : retain_cap_(retain_cap) {}

  ~PinnedStagingSlab() { clear(); }

  bool acquire(size_t bytes, PinnedSlabLease &out, std::string &err) {
    out.release();
    const size_t need = std::max<size_t>(16u, align_up16(bytes));
    if (need > retain_cap_) {
      void *tmp = nullptr;
      if (cudaHostAlloc(&tmp, need, cudaHostAllocDefault) != cudaSuccess || !tmp) {
        err = "mongrel_kv_io_error: cudaHostAlloc failed for oversized pinned staging slab";
        return false;
      }
      out.ptr = static_cast<uint8_t *>(tmp);
      out.size = need;
      out.owned_temp = true;
      return true;
    }
    std::unique_lock<std::mutex> lk(mu_);
    if (cap_ < need) {
      if (buf_ != nullptr) {
        (void)cudaFreeHost(buf_);
        buf_ = nullptr;
        cap_ = 0u;
      }
      void *p = nullptr;
      if (cudaHostAlloc(&p, need, cudaHostAllocDefault) != cudaSuccess || !p) {
        err = "mongrel_kv_io_error: cudaHostAlloc failed for pinned staging slab";
        return false;
      }
      buf_ = static_cast<uint8_t *>(p);
      cap_ = need;
    }
    out.ptr = buf_;
    out.size = need;
    out.owned_temp = false;
    out.lock = std::move(lk);
    return true;
  }

  void clear() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (buf_ != nullptr) {
      const cudaError_t e = cudaFreeHost(buf_);
      (void)e;
      buf_ = nullptr;
      cap_ = 0u;
    }
  }

private:
  std::mutex mu_;
  uint8_t *buf_ = nullptr;
  size_t cap_ = 0u;
  size_t retain_cap_ = kDefaultPinnedSlabMaxBytes;
};

struct CachedFnSlabEntry {
  struct QsaSpan {
    size_t kvi = 0u;
    size_t kh_off = 0u, vh_off = 0u, idx_off = 0u, cbk_off = 0u;
  };
  struct GdnSpan {
    size_t gi = 0u;
    bool has_state = false;
    bool has_conv = false;
    size_t state_off = 0u;
    size_t conv_off = 0u;
    size_t conv_bytes = 0u;
  };
  std::shared_ptr<uint8_t> d_slab;
  size_t slab_bytes = 0u;
  size_t need_pages = 0u;
  size_t kv_page_bytes = 0u;
  size_t idx_page_bytes = 0u;
  size_t cbk_page_bytes = 0u;
  size_t gdn_state_bytes = 0u;
  bool has_ple = false;
  size_t ple_off = 0u;
  size_t ple_bytes = 0u;
  bool seen_mtp = false;
  bool has_mtp_h = false;
  size_t mtp_h_off = 0u;
  size_t mtp_h_bytes = 0u;
  std::vector<uint16_t> mtp_h_host;
  std::vector<QsaSpan> qsa;
  std::vector<GdnSpan> gdn;
  uint32_t n_pos = 0u;
  std::vector<int> tok_hist;
  int ple_tok[2] = {0, 0};
  uint8_t model_fp[MK_FINGERPRINT_BYTES] = {};
  uint8_t tok_fp[MK_FINGERPRINT_BYTES] = {};
  uint8_t adapter_fp[MK_FINGERPRINT_BYTES] = {};
  uint8_t prefix_tok_sha[MK_FINGERPRINT_BYTES] = {};
};

struct CachedGlSlabEntry {
  struct LayerSpan {
    uint16_t lid = 0u;
    bool is_swa = false;
    bool active = false;
    size_t k_off = 0u;
    size_t v_off = 0u;
    size_t bytes = 0u;
  };
  std::shared_ptr<uint8_t> d_slab;
  size_t slab_bytes = 0u;
  size_t need_pages = 0u;
  size_t page_bytes = 0u;
  uint32_t end_pos = 0u;
  int swa_min_pos = 0;
  size_t page_swa_cnt = 0u;
  std::vector<LayerSpan> layers;
};

struct GpuHydratedEntry {
  bool is_fn = false;
  size_t nbytes = 0u;
  std::shared_ptr<CachedFnSlabEntry> fn;
  std::shared_ptr<CachedGlSlabEntry> gl;
};

inline std::shared_ptr<uint8_t> alloc_device_slab(size_t bytes, std::string &err) {
  const size_t alloc_n = std::max<size_t>(16u, bytes);
  void *dev = nullptr;
  if (cudaMalloc(&dev, alloc_n) != cudaSuccess || !dev) {
    err = "mongrel_kv_io_error: cudaMalloc failed for GPU hydrated slab";
    return {};
  }
  return std::shared_ptr<uint8_t>(static_cast<uint8_t *>(dev), [](uint8_t *p) noexcept {
    if (p != nullptr) {
      const cudaError_t e = cudaFree(p);
      (void)e;
    }
  });
}

class GpuHydratedCache {
public:
  GpuHydratedCache() noexcept {
    max_bytes_ = env_size_mb("INFERD_MONGREL_KV_GPU_CACHE_MB", kDefaultGpuHydratedCacheBytes);
    max_entries_ = env_size_count("INFERD_MONGREL_KV_GPU_CACHE_ENTRIES", kDefaultGpuHydratedCacheEntries);
  }

  ~GpuHydratedCache() { clear(); }

  void set_limits(size_t max_bytes, size_t max_entries) {
    std::lock_guard<std::mutex> lk(mu_);
    max_bytes_ = max_bytes;
    max_entries_ = max_entries;
    evict_locked(0u, 0u);
  }

  size_t max_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_bytes_;
  }

  size_t max_entries() const {
    std::lock_guard<std::mutex> lk(mu_);
    return max_entries_;
  }

  bool contains(const std::string &key) const {
    std::lock_guard<std::mutex> lk(mu_);
    return map_.find(key) != map_.end();
  }

  std::optional<GpuHydratedEntry> lookup_hit_only(const std::string &key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it == map_.end()) return std::nullopt;
    lru_.splice(lru_.begin(), lru_, it->second);
    ++hits_;
    return it->second->second;
  }

  std::optional<GpuHydratedEntry> get(const std::string &key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = map_.find(key);
    if (it == map_.end()) {
      ++misses_;
      return std::nullopt;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    ++hits_;
    return it->second->second;
  }

  void set_path_meta_limit(size_t max_entries) {
    std::lock_guard<std::mutex> lk(mu_);
    path_meta_max_entries_ = max_entries;
    while (path_meta_lru_.size() > path_meta_max_entries_) {
      auto last = std::prev(path_meta_lru_.end());
      path_meta_map_.erase(last->first);
      path_meta_lru_.erase(last);
    }
  }

  PathMetaLookupStatus lookup_path_meta(const std::string &pm_key, const BundleStatIdentity &cur_bid,
                                        PathMetaEntry &out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = path_meta_map_.find(pm_key);
    if (it == path_meta_map_.end()) {
      ++stat_path_misses_;
      return PathMetaLookupStatus::kMiss;
    }
    if (it->second->second.bundle_id == cur_bid) {
      path_meta_lru_.splice(path_meta_lru_.begin(), path_meta_lru_, it->second);
      out = it->second->second;
      return PathMetaLookupStatus::kHit;
    }
    // Stat identity mismatch (including same-size overwrite + mtime restore changing ctime):
    // evict stale metadata entry fail-closed immediately.
    path_meta_lru_.erase(it->second);
    path_meta_map_.erase(it);
    ++stat_path_stale_evictions_;
    return PathMetaLookupStatus::kStaleEvicted;
  }

  bool lookup_path_meta_immutable(const std::string &pm_key, PathMetaEntry &out) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = path_meta_map_.find(pm_key);
    if (it == path_meta_map_.end()) return false;
    path_meta_lru_.splice(path_meta_lru_.begin(), path_meta_lru_, it->second);
    out = it->second->second;
    return true;
  }

  void put_path_meta(const std::string &pm_key, PathMetaEntry entry) {
    std::lock_guard<std::mutex> lk(mu_);
    if (path_meta_max_entries_ == 0u) return;
    auto it = path_meta_map_.find(pm_key);
    if (it != path_meta_map_.end()) {
      path_meta_lru_.erase(it->second);
      path_meta_map_.erase(it);
    }
    while (path_meta_lru_.size() >= path_meta_max_entries_) {
      auto last = std::prev(path_meta_lru_.end());
      path_meta_map_.erase(last->first);
      path_meta_lru_.erase(last);
    }
    path_meta_lru_.emplace_front(pm_key, std::move(entry));
    path_meta_map_[pm_key] = path_meta_lru_.begin();
  }

  void evict_path_meta(const std::string &pm_key) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = path_meta_map_.find(pm_key);
    if (it != path_meta_map_.end()) {
      path_meta_lru_.erase(it->second);
      path_meta_map_.erase(it);
    }
  }

  void clear_path_meta() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    path_meta_map_.clear();
    path_meta_lru_.clear();
  }

  void invalidate_path_meta_for_tenant(const std::string &tenant_id) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = path_meta_lru_.begin(); it != path_meta_lru_.end(); ) {
      if (it->second.tenant_id == tenant_id) {
        path_meta_map_.erase(it->first);
        it = path_meta_lru_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void invalidate_path_meta_for_path(const std::string &path) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = path_meta_lru_.begin(); it != path_meta_lru_.end(); ) {
      if (it->second.page_path == path || it->second.manifest_path == path || it->second.raw_path == path) {
        path_meta_map_.erase(it->first);
        it = path_meta_lru_.erase(it);
      } else {
        ++it;
      }
    }
  }

  void record_stat_path_hit() {
    std::lock_guard<std::mutex> lk(mu_);
    ++stat_path_hits_;
  }

  void record_stat_path_miss() {
    std::lock_guard<std::mutex> lk(mu_);
    ++stat_path_misses_;
  }

  void record_disk_read() {
    std::lock_guard<std::mutex> lk(mu_);
    ++disk_reads_;
  }

  void record_pinned_h2d() {
    std::lock_guard<std::mutex> lk(mu_);
    ++pinned_h2d_slabs_;
  }

  void record_d2d_hydration() {
    std::lock_guard<std::mutex> lk(mu_);
    ++d2d_hydrations_;
  }

  bool put(const std::string &key, GpuHydratedEntry entry) {
    std::lock_guard<std::mutex> lk(mu_);
    if (max_entries_ == 0u || max_bytes_ == 0u || entry.nbytes > max_bytes_) {
      return false;
    }
    auto it = map_.find(key);
    if (it != map_.end()) {
      total_bytes_ -= it->second->second.nbytes;
      lru_.erase(it->second);
      map_.erase(it);
    }
    evict_locked(entry.nbytes, 1u);
    if (lru_.size() >= max_entries_ || total_bytes_ + entry.nbytes > max_bytes_) {
      return false;
    }
    total_bytes_ += entry.nbytes;
    lru_.emplace_front(key, std::move(entry));
    map_[key] = lru_.begin();
    return true;
  }

  void clear() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    map_.clear();
    lru_.clear();
    total_bytes_ = 0u;
    path_meta_map_.clear();
    path_meta_lru_.clear();
  }

  GpuHydratedCacheStats stats() const {
    std::lock_guard<std::mutex> lk(mu_);
    GpuHydratedCacheStats s;
    s.hits = hits_;
    s.misses = misses_;
    s.evictions = evictions_;
    s.pinned_h2d_slabs = pinned_h2d_slabs_;
    s.d2d_hydrations = d2d_hydrations_;
    s.stat_path_hits = stat_path_hits_;
    s.stat_path_misses = stat_path_misses_;
    s.stat_path_stale_evictions = stat_path_stale_evictions_;
    s.disk_reads = disk_reads_;
    s.entries = lru_.size();
    s.total_bytes = total_bytes_;
    s.max_bytes = max_bytes_;
    s.max_entries = max_entries_;
    s.path_meta_entries = path_meta_lru_.size();
    s.path_meta_max_entries = path_meta_max_entries_;
    return s;
  }

  void reset_stats() {
    std::lock_guard<std::mutex> lk(mu_);
    hits_ = 0u;
    misses_ = 0u;
    evictions_ = 0u;
    pinned_h2d_slabs_ = 0u;
    d2d_hydrations_ = 0u;
    stat_path_hits_ = 0u;
    stat_path_misses_ = 0u;
    stat_path_stale_evictions_ = 0u;
    disk_reads_ = 0u;
  }

private:
  static size_t env_size_mb(const char *name, size_t fallback) noexcept {
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    char *end = nullptr;
    const unsigned long long mb = std::strtoull(v, &end, 10);
    if (!end || *end != '\0') return fallback;
    if (mb > (std::numeric_limits<size_t>::max() >> 20u)) return fallback;
    return static_cast<size_t>(mb) << 20u;
  }

  static size_t env_size_count(const char *name, size_t fallback) noexcept {
    const char *v = std::getenv(name);
    if (!v || !*v) return fallback;
    char *end = nullptr;
    const unsigned long long n = std::strtoull(v, &end, 10);
    if (!end || *end != '\0') return fallback;
    return static_cast<size_t>(n);
  }

  void evict_locked(size_t incoming_bytes, size_t incoming_entries) noexcept {
    while (!lru_.empty() &&
           (lru_.size() + incoming_entries > max_entries_ ||
            total_bytes_ + incoming_bytes > max_bytes_ ||
            max_entries_ == 0u || max_bytes_ == 0u)) {
      auto last = std::prev(lru_.end());
      total_bytes_ -= last->second.nbytes;
      map_.erase(last->first);
      lru_.erase(last);
      ++evictions_;
    }
  }

  mutable std::mutex mu_;
  size_t max_bytes_ = kDefaultGpuHydratedCacheBytes;
  size_t max_entries_ = kDefaultGpuHydratedCacheEntries;
  size_t path_meta_max_entries_ = kDefaultPathMetaCacheEntries;
  size_t total_bytes_ = 0u;
  uint64_t hits_ = 0u;
  uint64_t misses_ = 0u;
  uint64_t evictions_ = 0u;
  uint64_t pinned_h2d_slabs_ = 0u;
  uint64_t d2d_hydrations_ = 0u;
  uint64_t stat_path_hits_ = 0u;
  uint64_t stat_path_misses_ = 0u;
  uint64_t stat_path_stale_evictions_ = 0u;
  uint64_t disk_reads_ = 0u;
  std::list<std::pair<std::string, GpuHydratedEntry>> lru_;
  std::unordered_map<std::string, std::list<std::pair<std::string, GpuHydratedEntry>>::iterator> map_;
  std::list<std::pair<std::string, PathMetaEntry>> path_meta_lru_;
  std::unordered_map<std::string, std::list<std::pair<std::string, PathMetaEntry>>::iterator> path_meta_map_;
};

inline PinnedStagingSlab &global_pinned_staging_slab() {
  static PinnedStagingSlab slab;
  return slab;
}

inline GpuHydratedCache &global_gpu_hydrated_cache() {
  static GpuHydratedCache cache;
  return cache;
}

inline void record_global_disk_read() noexcept {
  global_gpu_hydrated_cache().record_disk_read();
}

inline GpuHydratedCacheStats gpu_hydrated_cache_stats() {
  return global_gpu_hydrated_cache().stats();
}

inline void clear_gpu_hydrated_cache() noexcept {
  global_gpu_hydrated_cache().clear();
}

inline void invalidate_path_meta_cache() noexcept {
  global_gpu_hydrated_cache().clear_path_meta();
}

inline void invalidate_path_meta_for_tenant(const std::string &tenant_id) {
  global_gpu_hydrated_cache().invalidate_path_meta_for_tenant(tenant_id);
}

inline void invalidate_path_meta_for_path(const std::string &path) {
  global_gpu_hydrated_cache().invalidate_path_meta_for_path(path);
}

inline void set_path_meta_cache_limit(size_t max_entries) {
  global_gpu_hydrated_cache().set_path_meta_limit(max_entries);
}

inline void reset_gpu_hydrated_cache_stats() {
  global_gpu_hydrated_cache().reset_stats();
}

inline void set_gpu_hydrated_cache_limits(size_t max_bytes, size_t max_entries) {
  global_gpu_hydrated_cache().set_limits(max_bytes, max_entries);
}

inline void clear_pinned_staging_slab() noexcept {
  global_pinned_staging_slab().clear();
}

inline void append_lp_key(std::ostringstream &oss, std::string_view field) {
  oss << field.size() << ':' << field << '|';
}

inline std::string compute_policy_digest(const Policy &pol) {
  std::ostringstream oss;
  oss << "pol_v1|" << pol.allowed_dirs.size() << '|';
  for (const auto &d : pol.allowed_dirs) append_lp_key(oss, d.string());
  oss << (pol.expected_base_fingerprint ? 1 : 0) << '|';
  if (pol.expected_base_fingerprint) append_lp_key(oss, *pol.expected_base_fingerprint);
  oss << (pol.expected_is_oscar_rv_folded ? (*pol.expected_is_oscar_rv_folded ? 2 : 1) : 0) << '|';
  oss << (pol.expected_system_prompt_sha256 ? 1 : 0) << '|';
  if (pol.expected_system_prompt_sha256) append_lp_key(oss, *pol.expected_system_prompt_sha256);
  if (!pol.hmac_key.empty()) {
    uint8_t hd[MK_SHA256_BYTES];
    char hhex[MK_SHA256_HEX_LEN + 1u];
    mk_accel::sha256(pol.hmac_key.data(), pol.hmac_key.size(), hd);
    mk_accel::hex_encode(hd, MK_SHA256_BYTES, hhex);
    append_lp_key(oss, std::string_view(hhex, MK_SHA256_HEX_LEN));
  } else {
    oss << "0:|";
  }
  oss << (pol.require_manifest ? 1 : 0) << (pol.require_checksum ? 1 : 0)
      << (pol.require_system_prompt_sha256 ? 1 : 0) << (pol.require_base_fingerprint ? 1 : 0)
      << (pol.strict_bolt_geometry ? 1 : 0);
  const std::string raw = oss.str();
  uint8_t dig[MK_SHA256_BYTES];
  char hex[MK_SHA256_HEX_LEN + 1u];
  mk_accel::sha256(reinterpret_cast<const uint8_t *>(raw.data()), raw.size(), dig);
  mk_accel::hex_encode(dig, MK_SHA256_BYTES, hex);
  return std::string(hex, MK_SHA256_HEX_LEN);
}

inline std::string make_path_meta_key(const std::string &pol_digest, const CudaMongrelKvPageSpec &sp,
                                      bool is_hybrid) {
  std::ostringstream oss;
  append_lp_key(oss, "pm_v1");
  append_lp_key(oss, pol_digest);
  append_lp_key(oss, sp.tenant_id);
  oss << (is_hybrid ? 1 : 0) << '|';
  append_lp_key(oss, sp.path);
  append_lp_key(oss, sp.manifest_path);
  append_lp_key(oss, sp.raw_path);
  return oss.str();
}

inline PathMetaEntry build_path_meta_entry(const CudaMongrelKvPageSpec &sp, const BundleStatIdentity &bid,
                                           const VerifiedBundle &b, mk_format_t fmt) {
  PathMetaEntry e;
  e.bundle_id = bid;
  e.sha256 = b.sha256;
  std::memcpy(e.sha256_raw, b.sha256_raw, MK_SHA256_BYTES);
  e.crc32 = b.crc32;
  e.format = fmt;
  e.has_manifest = b.has_manifest;
  e.tenant_id = sp.tenant_id;
  e.page_path = sp.path;
  e.manifest_path = sp.manifest_path;
  e.raw_path = sp.raw_path;
  if (b.has_manifest) {
    e.has_captured_token_origin = (b.manifest.has_captured_token_origin != 0);
    e.captured_token_origin = b.manifest.captured_token_origin;
    if (b.manifest.has_system_prompt_sha256 && b.manifest.system_prompt_sha256.len > 0u) {
      e.manifest_system_prompt_sha256.assign(b.manifest.system_prompt_sha256.ptr,
                                            b.manifest.system_prompt_sha256.len);
    }
    if (b.manifest.has_base_fingerprint && b.manifest.base_fingerprint.has_vo_basis_sha256 &&
        b.manifest.base_fingerprint.vo_basis_sha256.len > 0u) {
      e.manifest_vo_basis_sha256.assign(b.manifest.base_fingerprint.vo_basis_sha256.ptr,
                                        b.manifest.base_fingerprint.vo_basis_sha256.len);
    }
    if (b.manifest.has_prefix_token_sha256 && b.manifest.prefix_token_sha256.len > 0u) {
      e.manifest_prefix_token_sha256.assign(b.manifest.prefix_token_sha256.ptr,
                                            b.manifest.prefix_token_sha256.len);
    }
    e.valid_from_ts = b.manifest.valid_from_ts;
    e.valid_to_ts = b.manifest.valid_to_ts;
  }
  return e;
}

inline bool validate_path_meta_request(const Policy &pol, const CudaMongrelKvPageSpec &sp, bool is_hybrid,
                                       const std::string &req_sys_sha, const PathMetaEntry &meta,
                                       std::string &eff_sys, std::string &eff_fp, std::string &err) {
  const mk_format_t want_fmt = is_hybrid ? MK_FORMAT_MHSP : MK_FORMAT_MKKV;
  if (meta.format != want_fmt) {
    err = is_hybrid
              ? "unsupported_mongrel_kv_architecture: Qwen4/Flash-Next CUDA engine requires MHSP page"
              : "unsupported_mongrel_kv_architecture: Muse-Glimmer CUDA engine requires MKKV page";
    return false;
  }
  if (is_hybrid && meta.has_manifest && meta.has_captured_token_origin && meta.captured_token_origin != 0u) {
    err = "mongrel_kv_security_error: hybrid manifest captured_token_origin must be 0 or absent";
    return false;
  }
  if (sp.has_expected_crc32 && meta.crc32 != sp.expected_crc32) {
    err = "mongrel_kv_security_error: CRC32 mismatch";
    return false;
  }
  if (!sp.expected_sha256.empty()) {
    uint8_t exp_d[MK_SHA256_BYTES];
    if (!detail::decode_cstr_hex32_trimmed(sp.expected_sha256.c_str(), exp_d) ||
        !mk_ct_eq(meta.sha256_raw, exp_d, MK_SHA256_BYTES)) {
      err = "mongrel_kv_security_error: SHA-256 digest mismatch";
      return false;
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
  const bool need_m = pol.manifest_required() || !sp.expected_system_prompt_sha256.empty() ||
                      !sp.expected_base_fingerprint.empty();
  if (need_m && !meta.has_manifest) {
    err = "mongrel_kv_security_error: manifest required by policy";
    return false;
  }
  if (meta.has_manifest) {
    const int64_t now_ts = static_cast<int64_t>(std::time(nullptr));
    if (now_ts < meta.valid_from_ts || (meta.valid_to_ts > 0 && now_ts > meta.valid_to_ts)) {
      err = "mongrel_kv_security_error: manifest validity window expired";
      return false;
    }
    if (!meta.manifest_system_prompt_sha256.empty()) {
      if (!req_sys_sha.empty() &&
          !mk_ct_eq_hex32(meta.manifest_system_prompt_sha256.c_str(), req_sys_sha.c_str())) {
        err = "mongrel_kv_security_error: system_prompt_sha256 disagrees with manifest";
        return false;
      }
      if (!sp.expected_system_prompt_sha256.empty() &&
          !mk_ct_eq_hex32(meta.manifest_system_prompt_sha256.c_str(), sp.expected_system_prompt_sha256.c_str())) {
        err = "mongrel_kv_security_error: request expected_system_prompt_sha256 disagrees with manifest";
        return false;
      }
    } else if (pol.require_system_prompt_sha256 || pol.expected_system_prompt_sha256 ||
               !sp.expected_system_prompt_sha256.empty()) {
      err = "mongrel_kv_security_error: manifest missing system_prompt_sha256";
      return false;
    }
    if (!sp.expected_base_fingerprint.empty()) {
      if (meta.manifest_vo_basis_sha256.empty() ||
          !mk_ct_eq_hex32(meta.manifest_vo_basis_sha256.c_str(), sp.expected_base_fingerprint.c_str())) {
        err = "mongrel_kv_security_error: request expected_base_fingerprint disagrees with manifest";
        return false;
      }
    }
  }
  eff_sys = !req_sys_sha.empty()
                ? req_sys_sha
                : (pol.expected_system_prompt_sha256 ? *pol.expected_system_prompt_sha256 : std::string());
  if (eff_sys.empty() && meta.has_manifest && !meta.manifest_system_prompt_sha256.empty()) {
    eff_sys = meta.manifest_system_prompt_sha256;
  }
  eff_fp = pol.expected_base_fingerprint ? *pol.expected_base_fingerprint : sp.expected_base_fingerprint;
  if (eff_fp.empty() && meta.has_manifest && !meta.manifest_vo_basis_sha256.empty()) {
    eff_fp = meta.manifest_vo_basis_sha256;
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

inline bool scatter_fn_from_slab(const FnGpuTarget &t, int slot, const std::vector<int> &pages,
                                 const CachedFnSlabEntry &e, const uint8_t *src_base,
                                 cudaMemcpyKind kind, std::string &err) {
  const size_t hcw = static_cast<size_t>(t.hc) * static_cast<size_t>(t.hidden);
  const size_t gdn_conv_dim = 2u * static_cast<size_t>(t.gdn_nk) * static_cast<size_t>(t.gdn_dk) +
                              static_cast<size_t>(t.gdn_nv) * static_cast<size_t>(t.gdn_dv);
  for (const auto &sq : e.qsa) {
    if (!mk_accel::coalesce_contiguous_page_runs(pages, e.need_pages, [&](size_t l0, size_t p0, size_t run) -> bool {
          if (cudaMemcpyAsync(static_cast<uint8_t *>(t.kc[sq.kvi]) + p0 * e.kv_page_bytes,
                              src_base + sq.kh_off + l0 * e.kv_page_bytes, run * e.kv_page_bytes,
                              kind, t.st) != cudaSuccess ||
              cudaMemcpyAsync(static_cast<uint8_t *>(t.vc[sq.kvi]) + p0 * e.kv_page_bytes,
                              src_base + sq.vh_off + l0 * e.kv_page_bytes, run * e.kv_page_bytes,
                              kind, t.st) != cudaSuccess ||
              cudaMemcpyAsync(static_cast<uint8_t *>(t.idxk[sq.kvi]) + p0 * e.idx_page_bytes,
                              src_base + sq.idx_off + l0 * e.idx_page_bytes, run * e.idx_page_bytes,
                              kind, t.st) != cudaSuccess ||
              cudaMemcpyAsync(static_cast<uint8_t *>(t.cbk[sq.kvi]) + p0 * e.cbk_page_bytes,
                              src_base + sq.cbk_off + l0 * e.cbk_page_bytes, run * e.cbk_page_bytes,
                              kind, t.st) != cudaSuccess) {
            err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading MHSP QSA page";
            return false;
          }
          return true;
        })) {
      return false;
    }
  }
  for (const auto &sg : e.gdn) {
    if (sg.has_state) {
      if (cudaMemcpyAsync(static_cast<uint8_t *>(t.gstate[sg.gi]) + static_cast<size_t>(slot) * e.gdn_state_bytes,
                          src_base + sg.state_off, e.gdn_state_bytes, kind, t.st) != cudaSuccess) {
        err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading GDN FP32 state";
        return false;
      }
    } else if (cudaMemsetAsync(static_cast<uint8_t *>(t.gstate[sg.gi]) + static_cast<size_t>(slot) * e.gdn_state_bytes,
                               0, e.gdn_state_bytes, t.st) != cudaSuccess) {
      err = "mongrel_kv_io_error: cudaMemsetAsync failed clearing GDN FP32 state";
      return false;
    }
    if (sg.has_conv) {
      if (cudaMemcpyAsync(static_cast<uint8_t *>(t.cstate[sg.gi]) + static_cast<size_t>(slot) * sg.conv_bytes,
                          src_base + sg.conv_off, sg.conv_bytes, kind, t.st) != cudaSuccess) {
        err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading GDN conv state";
        return false;
      }
    } else if (cudaMemsetAsync(static_cast<uint8_t *>(t.cstate[sg.gi]) + static_cast<size_t>(slot) * size_t{3} * gdn_conv_dim * 2u,
                               0, size_t{3} * gdn_conv_dim * 2u, t.st) != cudaSuccess) {
      err = "mongrel_kv_io_error: cudaMemsetAsync failed clearing GDN conv state";
      return false;
    }
  }
  if (t.has_mtp && !e.seen_mtp) {
    const size_t mtp_i = t.kc.size() - 1u;
    if (!mk_accel::coalesce_contiguous_page_runs(pages, e.need_pages, [&](size_t, size_t p0, size_t run) -> bool {
          if (cudaMemsetAsync(static_cast<uint8_t *>(t.kc[mtp_i]) + p0 * e.kv_page_bytes, 0,
                              run * e.kv_page_bytes, t.st) != cudaSuccess ||
              cudaMemsetAsync(static_cast<uint8_t *>(t.vc[mtp_i]) + p0 * e.kv_page_bytes, 0,
                              run * e.kv_page_bytes, t.st) != cudaSuccess ||
              cudaMemsetAsync(static_cast<uint8_t *>(t.idxk[mtp_i]) + p0 * e.idx_page_bytes, 0,
                              run * e.idx_page_bytes, t.st) != cudaSuccess ||
              cudaMemsetAsync(static_cast<uint8_t *>(t.cbk[mtp_i]) + p0 * e.cbk_page_bytes, 0,
                              run * e.cbk_page_bytes, t.st) != cudaSuccess) {
            err = "mongrel_kv_io_error: cudaMemsetAsync failed clearing unused MTP KV pages";
            return false;
          }
          return true;
        })) {
      return false;
    }
  }
  if (t.ple_cs && e.has_ple) {
    if (cudaMemcpyAsync(static_cast<uint8_t *>(t.ple_cs) + static_cast<size_t>(slot) * e.ple_bytes,
                        src_base + e.ple_off, e.ple_bytes, kind, t.st) != cudaSuccess) {
      err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading PLE conv state";
      return false;
    }
  }
  if (t.has_mtp && t.mtp_prev) {
    if (e.has_mtp_h) {
      if (cudaMemcpyAsync(static_cast<uint8_t *>(t.mtp_prev) + static_cast<size_t>(slot) * hcw * 2u,
                          src_base + e.mtp_h_off, e.mtp_h_bytes, kind, t.st) != cudaSuccess) {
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
  return true;
}

inline bool hydrate_fn_gpu(const Policy &pol, const FnGpuTarget &t, int slot, const std::vector<int> &pages,
                           const std::vector<CudaMongrelKvPageSpec> &specs, const std::string &req_sys_sha,
                           const std::string &req_salt, int &out_end_pos, std::vector<int> &out_toks,
                           int out_ple_tok[2], std::vector<uint16_t> &out_mtp_h, std::string &err) {
  if (!pol.enabled()) { err = "mongrel_kv_disabled: set INFERD_MONGREL_KV_DIR"; return false; }
  if (specs.size() != 1u) { err = "invalid_mongrel_kv_request: MHSP requires exactly one page"; return false; }
  if (specs[0].has_pos_offset && specs[0].pos_offset != 0u) { err = "invalid_mongrel_kv_page: MHSP requires pos_offset == 0"; return false; }
  if (t.kv8) { err = "unsupported_mongrel_kv_runtime: CUDA FN MHSP hydration requires BF16 KV (KV8=0)"; return false; }
  if (t.state_dtype != 0) { err = "unsupported_mongrel_kv_runtime: MHSP requires FP32 GDN state (STATE=fp32)"; return false; }

  auto chk_dig = [&](const uint8_t act[32], const std::string &want, const char *lbl) -> bool {
    if (want.empty()) return true;
    uint8_t exp[32];
    if (mk_hex_decode_32(want.c_str(), exp) != MK_OK || !mk_ct_eq(act, exp, 32u)) {
      err = std::string("mongrel_kv_security_error: MHSP ") + lbl + " mismatch";
      return false;
    }
    return true;
  };

  auto build_fn_cache_key = [&](const std::string &sha256, uint32_t crc32) -> std::string {
    std::ostringstream oss;
    append_lp_key(oss, "fn_v1");
    append_lp_key(oss, specs[0].tenant_id);
    append_lp_key(oss, sha256);
    oss << crc32 << '|' << t.n_layers << ',' << t.hidden << ',' << t.vocab << ',' << t.page_tokens << ','
        << t.att_kvh << ',' << t.att_d << ',' << t.idx_d << ',' << t.qsa_ratio << ',' << t.hc << ','
        << t.ple_hist << ',' << t.ple_conv_k << ',' << t.ple_ngram << ',' << t.ple_index << ','
        << t.eos << ',' << t.gdn_nk << ',' << t.gdn_nv << ',' << t.gdn_dk << ',' << t.gdn_dv << ','
        << t.gdn_dconv << ',' << t.full_attn_interval << ',' << (t.has_mtp ? 1 : 0) << ','
        << (t.ple_cs ? 1 : 0) << ',' << (t.mtp_prev ? 1 : 0) << '|';
    for (int ql : t.qsa_layers) oss << ql << ',';
    return oss.str();
  };

  auto &gpu_cache = global_gpu_hydrated_cache();
  const bool strict_reverify = effective_strict_disk_reverify(pol);
  const std::string pol_digest = compute_policy_digest(pol);
  const std::string pm_key = make_path_meta_key(pol_digest, specs[0], true);

  // TOCTOU-safe stat-verified hydrated-first fast path under default `immutable_page_cache = false`
  // (or opt-in `immutable_page_cache = true`): check confined stat + pins + GPU residency BEFORE
  // reading any page bytes from disk!
  if (!strict_reverify) {
    PathMetaEntry meta;
    bool have_meta = false;
    if (pol.immutable_page_cache) {
      have_meta = gpu_cache.lookup_path_meta_immutable(pm_key, meta);
    } else {
      BundleStatIdentity cur_bid;
      if (!stat_confined_bundle_multi(pol, specs[0], cur_bid, err)) return false;
      have_meta = (gpu_cache.lookup_path_meta(pm_key, cur_bid, meta) == PathMetaLookupStatus::kHit);
    }
    if (have_meta) {
      std::string fast_sys, fast_fp;
      if (!validate_path_meta_request(pol, specs[0], true, req_sys_sha, meta, fast_sys, fast_fp, err)) {
        return false;
      }
      const std::string fast_key = build_fn_cache_key(meta.sha256, meta.crc32);
      if (auto hit = gpu_cache.lookup_hit_only(fast_key); hit.has_value() && hit->is_fn && hit->fn && hit->fn->d_slab) {
        const auto &ce = *hit->fn;
        if (meta.has_manifest && !meta.manifest_prefix_token_sha256.empty()) {
          if (!chk_dig(ce.prefix_tok_sha, meta.manifest_prefix_token_sha256, "manifest prefix_token_sha256")) return false;
        }
        if (!chk_dig(ce.model_fp, specs[0].expected_model_fingerprint, "model_fingerprint") ||
            !chk_dig(ce.tok_fp, specs[0].expected_tokenizer_fingerprint, "tokenizer_fingerprint") ||
            !chk_dig(ce.adapter_fp, specs[0].expected_adapter_fingerprint, "adapter_fingerprint") ||
            !chk_dig(ce.prefix_tok_sha, specs[0].expected_prefix_token_sha256, "prefix_token_sha256")) {
          return false;
        }
        if (ce.n_pos > static_cast<uint32_t>(t.max_ctx)) {
          err = "invalid_mongrel_kv_page: MHSP n_pos exceeds max_ctx";
          return false;
        }
        if (!verify_salt(specs[0].tenant_id, 0u, fast_sys, fast_fp, {meta.sha256}, req_salt, err)) return false;
        if (pages.size() < ce.need_pages) {
          err = "invalid_mongrel_kv_page: insufficient allocated CUDA KV pages";
          return false;
        }
        if (!scatter_fn_from_slab(t, slot, pages, ce, ce.d_slab.get(), cudaMemcpyDeviceToDevice, err)) {
          return false;
        }
        gpu_cache.record_stat_path_hit();
        gpu_cache.record_d2d_hydration();
        out_mtp_h = ce.mtp_h_host;
        out_end_pos = static_cast<int>(ce.n_pos);
        out_toks = ce.tok_hist;
        out_ple_tok[0] = ce.ple_tok[0];
        out_ple_tok[1] = ce.ple_tok[1];
        return true;
      }
      // Hydrated cache miss: evict unbacked path-metadata entry and fall back to full disk read.
      gpu_cache.evict_path_meta(pm_key);
      gpu_cache.record_stat_path_miss();
    }
  }

  VerifiedBundle b;
  BundleStatIdentity stable_bid;
  if (!load_and_verify_bundle(pol, specs[0], true, req_sys_sha, b, err, &stable_bid)) return false;
  if (mk_detect_format(b.blob.data(), b.blob.size()) != MK_FORMAT_MHSP) {
    err = "unsupported_mongrel_kv_architecture: Qwen4/Flash-Next CUDA engine requires MHSP page";
    return false;
  }
  if (b.has_manifest && b.manifest.has_captured_token_origin && b.manifest.captured_token_origin != 0u) {
    err = "mongrel_kv_security_error: hybrid manifest captured_token_origin must be 0 or absent";
    return false;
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

  const std::string cache_key = build_fn_cache_key(b.sha256, b.crc32);

  if (auto hit = gpu_cache.get(cache_key); hit.has_value() && hit->is_fn && hit->fn && hit->fn->d_slab) {
    const auto &ce = *hit->fn;
    if (b.has_manifest && b.manifest.has_prefix_token_sha256 && b.manifest.prefix_token_sha256.len > 0u) {
      std::string mp(b.manifest.prefix_token_sha256.ptr, b.manifest.prefix_token_sha256.len);
      if (!chk_dig(ce.prefix_tok_sha, mp, "manifest prefix_token_sha256")) return false;
    }
    if (!chk_dig(ce.model_fp, specs[0].expected_model_fingerprint, "model_fingerprint") ||
        !chk_dig(ce.tok_fp, specs[0].expected_tokenizer_fingerprint, "tokenizer_fingerprint") ||
        !chk_dig(ce.adapter_fp, specs[0].expected_adapter_fingerprint, "adapter_fingerprint") ||
        !chk_dig(ce.prefix_tok_sha, specs[0].expected_prefix_token_sha256, "prefix_token_sha256")) {
      return false;
    }
    if (ce.n_pos > static_cast<uint32_t>(t.max_ctx)) {
      err = "invalid_mongrel_kv_page: MHSP n_pos exceeds max_ctx";
      return false;
    }
    if (!verify_salt(specs[0].tenant_id, 0u, eff_sys, eff_fp, {b.sha256}, req_salt, err)) return false;
    if (pages.size() < ce.need_pages) {
      err = "invalid_mongrel_kv_page: insufficient allocated CUDA KV pages";
      return false;
    }
    if (!scatter_fn_from_slab(t, slot, pages, ce, ce.d_slab.get(), cudaMemcpyDeviceToDevice, err)) {
      return false;
    }
    if (!strict_reverify && stable_bid.page.valid) {
      gpu_cache.put_path_meta(pm_key, build_path_meta_entry(specs[0], stable_bid, b, MK_FORMAT_MHSP));
    }
    gpu_cache.record_d2d_hydration();
    out_mtp_h = ce.mtp_h_host;
    out_end_pos = static_cast<int>(ce.n_pos);
    out_toks = ce.tok_hist;
    out_ple_tok[0] = ce.ple_tok[0];
    out_ple_tok[1] = ce.ple_tok[1];
    return true;
  }

  mk_mhsp_page_t pg{};
  const mk_status_t dst = mk_mhsp_decode(b.blob.data(), b.blob.size(), &pg);
  if (dst != MK_OK) { err = std::string("invalid_mongrel_kv_page: ") + mk_status_str(dst); return false; }
  struct PgFree { mk_mhsp_page_t *p; ~PgFree() { mk_mhsp_page_free(p); } } guard{&pg};

  // Verify hybrid envelope fingerprints & tok_hist bounds + SHA256.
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
  if (n_pos > 0u && (!pg.tok_hist || pg.tok_hist_len != n_pos)) {
    err = "invalid_mongrel_kv_page: MHSP tok_hist mismatch";
    return false;
  }
  if (!verify_salt(specs[0].tenant_id, 0u, eff_sys, eff_fp, {b.sha256}, req_salt, err)) return false;

  const size_t page_toks = static_cast<size_t>(t.page_tokens);
  const size_t need_pages = (static_cast<size_t>(n_pos) + page_toks - 1u) / page_toks;
  if (pages.size() < need_pages) { err = "invalid_mongrel_kv_page: insufficient allocated CUDA KV pages"; return false; }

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
  if (t.ple_cs && pg.ple_conv && pg.ple_conv_len > 0u &&
      pg.ple_conv_len != static_cast<size_t>(t.ple_hist) * hcw) {
    err = "invalid_mongrel_kv_page: ple_conv size disagrees with PLE_HIST * HCW";
    return false;
  }

  // Compute exact 16-byte-aligned contiguous layout inside ONE pinned host staging slab.
  auto entry = std::make_shared<CachedFnSlabEntry>();
  entry->need_pages = need_pages;
  entry->kv_page_bytes = kv_page_elems * 2u;
  entry->idx_page_bytes = idx_page_elems * 2u;
  entry->cbk_page_bytes = cbk_page_elems * 2u;
  entry->gdn_state_bytes = gdn_s_elems * 4u;
  entry->seen_mtp = seen_mtp;
  entry->n_pos = n_pos;
  std::memcpy(entry->model_fp, pg.envelope.model_fingerprint, MK_FINGERPRINT_BYTES);
  std::memcpy(entry->tok_fp, pg.envelope.tokenizer_fingerprint, MK_FINGERPRINT_BYTES);
  std::memcpy(entry->adapter_fp, pg.envelope.adapter_fingerprint, MK_FINGERPRINT_BYTES);
  std::memcpy(entry->prefix_tok_sha, pg.envelope.prefix_token_sha256, MK_FINGERPRINT_BYTES);

  struct LayerWork {
    size_t row_idx = 0u;
    bool is_gdn = false;
    size_t out_idx = 0u;
  };
  std::vector<LayerWork> work;
  work.reserve(pg.n_layer_rows);
  size_t slab_cursor = 0u;
  auto alloc_span = [&](size_t bytes) -> size_t {
    const size_t off = align_up16(slab_cursor);
    slab_cursor = off + bytes;
    return off;
  };

  for (size_t i = 0u; i < pg.n_layer_rows; ++i) {
    const auto &l = pg.layers[i];
    if (l.row.layer_type == MK_MHSP_LAYER_TYPE_QSA || l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP) {
      if (l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP && !t.has_mtp) continue;
      CachedFnSlabEntry::QsaSpan sp{};
      sp.kvi = (l.row.layer_type == MK_MHSP_LAYER_TYPE_MTP)
                   ? (t.kc.size() - 1u)
                   : static_cast<size_t>(qsa_idx[l.row.layer_id]);
      sp.kh_off = alloc_span(need_pages * entry->kv_page_bytes);
      sp.vh_off = alloc_span(need_pages * entry->kv_page_bytes);
      sp.idx_off = alloc_span(need_pages * entry->idx_page_bytes);
      sp.cbk_off = alloc_span(need_pages * entry->cbk_page_bytes);
      work.push_back({i, false, entry->qsa.size()});
      entry->qsa.push_back(sp);
    } else if (l.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
      CachedFnSlabEntry::GdnSpan sp{};
      sp.gi = static_cast<size_t>(gdn_idx[l.row.layer_id]);
      sp.has_state = (l.gdn_state != nullptr);
      sp.has_conv = (l.gdn_conv_state != nullptr);
      if (sp.has_state) sp.state_off = alloc_span(entry->gdn_state_bytes);
      if (sp.has_conv) {
        sp.conv_bytes = l.gdn_conv_len * 2u;
        sp.conv_off = alloc_span(sp.conv_bytes);
      }
      work.push_back({i, true, entry->gdn.size()});
      entry->gdn.push_back(sp);
    }
  }
  if (t.ple_cs) {
    entry->has_ple = true;
    entry->ple_bytes = static_cast<size_t>(t.ple_hist) * hcw * 2u;
    entry->ple_off = alloc_span(entry->ple_bytes);
  }
  if (t.has_mtp && t.mtp_prev && seen_mtp && pg.last_h_nextn && pg.last_h_nextn_len == hcw) {
    entry->has_mtp_h = true;
    entry->mtp_h_bytes = hcw * 2u;
    entry->mtp_h_off = alloc_span(entry->mtp_h_bytes);
  }
  entry->slab_bytes = align_up16(slab_cursor);

  PinnedSlabLease pinned;
  if (!global_pinned_staging_slab().acquire(entry->slab_bytes, pinned, err)) return false;
  if (entry->slab_bytes > 0u) std::memset(pinned.ptr, 0, entry->slab_bytes);

  const size_t total_kv_elems = static_cast<size_t>(n_pos) * static_cast<size_t>(t.att_kvh) * static_cast<size_t>(t.att_d);
  const size_t att_kvh_sz = static_cast<size_t>(t.att_kvh);
  const size_t att_d_sz = static_cast<size_t>(t.att_d);
  const size_t idx_d_sz = static_cast<size_t>(t.idx_d);

  // Phase 1: parallel direct wire -> BF16/FP32 staging directly into the contiguous pinned host slab!
  if (!mk_accel::parallel_for(work.size(), 16u, [&](size_t wi, std::string &lerr) -> bool {
        const auto &w = work[wi];
        const auto &l = pg.layers[w.row_idx];
        if (!w.is_gdn) {
          const auto &sq = entry->qsa[w.out_idx];
          auto *kh_base = reinterpret_cast<uint16_t *>(pinned.ptr + sq.kh_off);
          auto *vh_base = reinterpret_cast<uint16_t *>(pinned.ptr + sq.vh_off);
          auto *idx_base = reinterpret_cast<uint16_t *>(pinned.ptr + sq.idx_off);
          auto *cbk_base = reinterpret_cast<uint16_t *>(pinned.ptr + sq.cbk_off);

          for (size_t pi = 0u; pi < need_pages; ++pi) {
            uint16_t *kh_page = kh_base + pi * kv_page_elems;
            uint16_t *vh_page = vh_base + pi * kv_page_elems;
            uint16_t *idx_page = idx_base + pi * idx_page_elems;
            uint16_t *cbk_page = cbk_base + pi * cbk_page_elems;
            const uint32_t base_pos = static_cast<uint32_t>(pi * page_toks);
            if (total_kv_elems > 0u) {
              for (int off = 0; off < t.page_tokens; ++off) {
                const uint32_t pos = base_pos + static_cast<uint32_t>(off);
                if (pos >= n_pos) break;
                for (size_t kh = 0u; kh < att_kvh_sz; ++kh) {
                  const size_t elem_off = (static_cast<size_t>(pos) * att_kvh_sz + kh) * att_d_sz;
                  const size_t dst_off = (kh * page_toks + static_cast<size_t>(off)) * att_d_sz;
                  if (mk_accel::hybrid_kv_dequant_range_to_bf16(
                          l.k_bytes, l.kv_bytes_len, h.kv_type, total_kv_elems, elem_off, att_d_sz,
                          kh_page + dst_off) != mk_accel::kWireOk ||
                      mk_accel::hybrid_kv_dequant_range_to_bf16(
                          l.v_bytes, l.kv_bytes_len, h.kv_type, total_kv_elems, elem_off, att_d_sz,
                          vh_page + dst_off) != mk_accel::kWireOk) {
                    lerr = "invalid_mongrel_kv_page: MHSP K/V direct BF16 dequantize failed";
                    return false;
                  }
                }
              }
            }
            if (l.indexer_ring && l.row.pool_stride > 0u) {
              const uint32_t rem = n_pos % l.row.pool_stride;
              const uint32_t tbase = n_pos - rem;
              for (uint32_t m = 0u; m < rem; ++m) {
                const uint32_t pos = tbase + m;
                if (pos < base_pos || pos >= base_pos + static_cast<uint32_t>(t.page_tokens)) continue;
                const size_t rslot = pos & (MK_MHSP_INDEXER_RING_ENTRIES - 1u);
                if (!mk_accel::narrow_f32_to_bf16_into(
                        l.indexer_ring + rslot * idx_d_sz, idx_d_sz,
                        idx_page + static_cast<size_t>(pos - base_pos) * idx_d_sz)) {
                  lerr = "invalid_mongrel_kv_page: non-finite value during BF16 narrowing";
                  return false;
                }
              }
            }
            if (l.indexer_pooled_keys && l.row.n_pool > 0u) {
              const uint32_t gpp = static_cast<uint32_t>(t.page_tokens / t.qsa_ratio);
              const uint32_t g0 = static_cast<uint32_t>(pi) * gpp;
              if (g0 < l.row.n_pool) {
                const uint32_t g_cnt = std::min(gpp, l.row.n_pool - g0);
                if (!mk_accel::narrow_f32_to_bf16_into(
                        l.indexer_pooled_keys + static_cast<size_t>(g0) * idx_d_sz,
                        static_cast<size_t>(g_cnt) * idx_d_sz, cbk_page)) {
                  lerr = "invalid_mongrel_kv_page: non-finite value during BF16 narrowing";
                  return false;
                }
              }
            }
          }
          return true;
        }

        const auto &sg = entry->gdn[w.out_idx];
        if (sg.has_state) {
          auto *dst_state = reinterpret_cast<float *>(pinned.ptr + sg.state_off);
          if (!mk_accel::transpose_gdn_nv_dv_dk_to_nv_dk_dv(
                  l.gdn_state, dst_state,
                  static_cast<size_t>(t.gdn_nv), static_cast<size_t>(t.gdn_dv), static_cast<size_t>(t.gdn_dk))) {
            lerr = "invalid_mongrel_kv_page: non-finite GDN state";
            return false;
          }
        }
        if (sg.has_conv) {
          auto *dst_conv = reinterpret_cast<uint16_t *>(pinned.ptr + sg.conv_off);
          if (!mk_accel::narrow_f32_to_bf16_into(l.gdn_conv_state, l.gdn_conv_len, dst_conv)) {
            lerr = "invalid_mongrel_kv_page: non-finite value during BF16 narrowing";
            return false;
          }
        }
        return true;
      }, err)) {
    return false;
  }

  if (entry->has_ple && pg.ple_conv && pg.ple_conv_len > 0u) {
    auto *dst_ple = reinterpret_cast<uint16_t *>(pinned.ptr + entry->ple_off);
    if (!mk_accel::narrow_f32_to_bf16_into(pg.ple_conv, pg.ple_conv_len, dst_ple)) {
      err = "invalid_mongrel_kv_page: non-finite value during BF16 narrowing";
      return false;
    }
  }
  if (entry->has_mtp_h) {
    auto *dst_mtp = reinterpret_cast<uint16_t *>(pinned.ptr + entry->mtp_h_off);
    if (!mk_accel::narrow_f32_to_bf16_into(pg.last_h_nextn, hcw, dst_mtp)) {
      err = "invalid_mongrel_kv_page: non-finite value during BF16 narrowing";
      return false;
    }
    entry->mtp_h_host.assign(dst_mtp, dst_mtp + hcw);
  }

  entry->tok_hist.resize(n_pos);
  for (uint32_t i = 0u; i < n_pos; ++i) entry->tok_hist[i] = static_cast<int>(pg.tok_hist[i]);
  entry->ple_tok[0] = n_pos >= 2u ? entry->tok_hist[n_pos - 2u] : t.eos;
  entry->ple_tok[1] = n_pos >= 1u ? entry->tok_hist[n_pos - 1u] : t.eos;

  // Phase 2: 1 single pinned H2D slab upload + GPU D2D scatter (when cacheable), or direct pinned H2D scatter.
  const bool want_cache =
      gpu_cache.max_entries() > 0u && gpu_cache.max_bytes() > 0u && entry->slab_bytes <= gpu_cache.max_bytes();
  if (want_cache) {
    entry->d_slab = alloc_device_slab(entry->slab_bytes, err);
    if (!entry->d_slab) return false;
    if (entry->slab_bytes > 0u &&
        cudaMemcpyAsync(entry->d_slab.get(), pinned.ptr, entry->slab_bytes, cudaMemcpyHostToDevice, t.st) != cudaSuccess) {
      err = "mongrel_kv_io_error: pinned slab cudaMemcpyAsync H2D failed";
      return false;
    }
    gpu_cache.record_pinned_h2d();
    if (!scatter_fn_from_slab(t, slot, pages, *entry, entry->d_slab.get(), cudaMemcpyDeviceToDevice, err)) {
      return false;
    }
    GpuHydratedEntry ge;
    ge.is_fn = true;
    ge.nbytes = entry->slab_bytes;
    ge.fn = entry;
    (void)gpu_cache.put(cache_key, std::move(ge));
    if (!strict_reverify && stable_bid.page.valid) {
      gpu_cache.put_path_meta(pm_key, build_path_meta_entry(specs[0], stable_bid, b, MK_FORMAT_MHSP));
    }
  } else {
    gpu_cache.record_pinned_h2d();
    if (!scatter_fn_from_slab(t, slot, pages, *entry, pinned.ptr, cudaMemcpyHostToDevice, err)) {
      return false;
    }
  }

  out_mtp_h = entry->mtp_h_host;
  out_end_pos = static_cast<int>(n_pos);
  out_toks = entry->tok_hist;
  out_ple_tok[0] = entry->ple_tok[0];
  out_ple_tok[1] = entry->ple_tok[1];
  return true;
}

// Live CUDA GPU hydration target descriptor for Muse Glimmer 1.5 30B / Gemma 4 (gl_model.cu exact layouts).
struct GlGpuTarget {
  int n_layers = 52, hkv = 2, dh = 128, kpage = 256, max_ctx = 131072, max_slots = 1, ring_cap = 2048, max_rows = 2048;
  std::vector<uint8_t *> kc, vc; // per layer: global [n_pages][kpage][hkv*dh] bf16
  std::vector<int> sidx;         // layer -> sliding idx (-1 = global)
  uint8_t *ringk = nullptr, *ringv = nullptr;
  cudaStream_t st = nullptr;
};

inline bool scatter_gl_from_slab(const GlGpuTarget &t, int slot, const std::vector<int> &pages,
                                 const CachedGlSlabEntry &e, const uint8_t *src_base,
                                 cudaMemcpyKind kind, std::string &err) {
  const size_t kvc = static_cast<size_t>(t.hkv) * static_cast<size_t>(t.dh);
  const size_t rowb_swa = kvc * 2u;
  const size_t ring_app_swa =
      (static_cast<size_t>(t.max_slots) * static_cast<size_t>(t.ring_cap) + static_cast<size_t>(t.max_rows)) * rowb_swa;
  if (t.ringk && t.ringv && e.page_swa_cnt == 0u) {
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
  for (const auto &sl : e.layers) {
    if (!sl.active) continue;
    if (sl.is_swa) {
      const size_t loff = static_cast<size_t>(t.sidx[sl.lid]) * ring_app_swa +
                          static_cast<size_t>(slot) * static_cast<size_t>(t.ring_cap) * rowb_swa;
      if (cudaMemcpyAsync(t.ringk + loff, src_base + sl.k_off, sl.bytes, kind, t.st) != cudaSuccess ||
          cudaMemcpyAsync(t.ringv + loff, src_base + sl.v_off, sl.bytes, kind, t.st) != cudaSuccess) {
        err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading Glimmer SWA ring";
        return false;
      }
    } else {
      if (!mk_accel::coalesce_contiguous_page_runs(pages, e.need_pages, [&](size_t l0, size_t p0, size_t run) -> bool {
            if (cudaMemcpyAsync(t.kc[sl.lid] + p0 * e.page_bytes, src_base + sl.k_off + l0 * e.page_bytes,
                                run * e.page_bytes, kind, t.st) != cudaSuccess ||
                cudaMemcpyAsync(t.vc[sl.lid] + p0 * e.page_bytes, src_base + sl.v_off + l0 * e.page_bytes,
                                run * e.page_bytes, kind, t.st) != cudaSuccess) {
              err = "mongrel_kv_io_error: cudaMemcpyAsync failed uploading Glimmer global KV page";
              return false;
            }
            return true;
          })) {
        return false;
      }
    }
  }
  if (cudaStreamSynchronize(t.st) != cudaSuccess) {
    err = "mongrel_kv_io_error: cudaStreamSynchronize failed after MKKV upload";
    return false;
  }
  return true;
}

inline bool hydrate_gl_gpu(const Policy &pol, const GlGpuTarget &t, int slot, const std::vector<int> &pages,
                           const std::vector<CudaMongrelKvPageSpec> &specs, const std::string &req_sys_sha,
                           const std::string &req_salt, int &out_end_pos, std::vector<int> &out_toks,
                           int &out_swa_min_pos, std::string &err) {
  if (!pol.enabled()) { err = "mongrel_kv_disabled: set INFERD_MONGREL_KV_DIR"; return false; }
  if (specs.empty() || specs.size() > 16u) { err = "invalid_mongrel_kv_request: invalid page count"; return false; }

  const uint32_t start_pos = specs[0].has_pos_offset ? specs[0].pos_offset : 0u;
  if (start_pos != 0u) {
    err = "invalid_mongrel_kv_page: CUDA GL hydration requires pos_offset == 0 (no unprefilled prefix gap)";
    return false;
  }

  for (size_t i = 0; i < specs.size(); ++i) {
    if (specs[i].tenant_id != specs[0].tenant_id) {
      err = "mongrel_kv_security_error: cross-tenant MKKV composition";
      return false;
    }
  }

  auto build_gl_cache_key = [&](const std::vector<std::string> &shas_v,
                                const std::vector<uint32_t> &crcs_v,
                                const std::vector<uint32_t> &origs_v) -> std::string {
    std::ostringstream oss;
    append_lp_key(oss, "gl_v1");
    append_lp_key(oss, specs[0].tenant_id);
    oss << start_pos << '|' << (pol.strict_bolt_geometry ? 1 : 0) << '|'
        << t.n_layers << ',' << t.hkv << ',' << t.dh << ',' << t.kpage << ','
        << t.ring_cap << ',' << ((t.ringk && t.ringv) ? 1 : 0) << '|';
    for (int l = 0; l < t.n_layers; ++l) oss << (t.sidx[l] < 0 ? 'G' : 'S');
    oss << '|' << shas_v.size() << '|';
    for (size_t i = 0; i < shas_v.size(); ++i) {
      append_lp_key(oss, shas_v[i]);
      oss << crcs_v[i] << ':' << origs_v[i] << ':'
          << (specs[i].has_pos_offset ? static_cast<int64_t>(specs[i].pos_offset) : int64_t{-1}) << '|';
    }
    return oss.str();
  };

  auto &gpu_cache = global_gpu_hydrated_cache();
  const bool strict_reverify = effective_strict_disk_reverify(pol);
  const std::string pol_digest = compute_policy_digest(pol);
  std::vector<std::string> pm_keys;
  pm_keys.reserve(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    pm_keys.push_back(make_path_meta_key(pol_digest, specs[i], false));
  }

  // TOCTOU-safe stat-verified hydrated-first fast path under default `immutable_page_cache = false`
  // (or opt-in `immutable_page_cache = true`): confine & stat + verify pins + probe GPU cache
  // BEFORE reading any page blob from disk!
  if (!strict_reverify) {
    std::vector<PathMetaEntry> metas(specs.size());
    bool all_meta_hit = true;
    for (size_t i = 0; i < specs.size(); ++i) {
      if (pol.immutable_page_cache) {
        if (!gpu_cache.lookup_path_meta_immutable(pm_keys[i], metas[i])) {
          all_meta_hit = false;
        }
      } else {
        BundleStatIdentity cur_bid;
        if (!stat_confined_bundle_multi(pol, specs[i], cur_bid, err)) return false;
        if (gpu_cache.lookup_path_meta(pm_keys[i], cur_bid, metas[i]) != PathMetaLookupStatus::kHit) {
          all_meta_hit = false;
        }
      }
    }
    if (all_meta_hit) {
      std::vector<std::string> fast_shas;
      std::vector<uint32_t> fast_crcs, fast_origs;
      fast_shas.reserve(specs.size());
      fast_crcs.reserve(specs.size());
      fast_origs.reserve(specs.size());
      std::string fast_sys, fast_fp;
      for (size_t i = 0; i < specs.size(); ++i) {
        std::string s_sys, s_fp;
        if (!validate_path_meta_request(pol, specs[i], false, req_sys_sha, metas[i], s_sys, s_fp, err)) {
          return false;
        }
        if (i == 0u) {
          fast_sys = std::move(s_sys);
          fast_fp = std::move(s_fp);
        }
        fast_shas.push_back(metas[i].sha256);
        fast_crcs.push_back(metas[i].crc32);
        fast_origs.push_back((metas[i].has_manifest && metas[i].has_captured_token_origin)
                                 ? metas[i].captured_token_origin
                                 : 0u);
      }
      const std::string fast_key = build_gl_cache_key(fast_shas, fast_crcs, fast_origs);
      if (auto hit = gpu_cache.lookup_hit_only(fast_key); hit.has_value() && !hit->is_fn && hit->gl && hit->gl->d_slab) {
        const auto &ce = *hit->gl;
        if (ce.end_pos > static_cast<uint32_t>(t.max_ctx)) {
          err = "invalid_mongrel_kv_page: MKKV exceeds max_ctx";
          return false;
        }
        if (!verify_salt(specs[0].tenant_id, start_pos, fast_sys, fast_fp, fast_shas, req_salt, err)) return false;
        if (pages.size() < ce.need_pages) {
          err = "invalid_mongrel_kv_page: insufficient allocated CUDA GL pages";
          return false;
        }
        if (!scatter_gl_from_slab(t, slot, pages, ce, ce.d_slab.get(), cudaMemcpyDeviceToDevice, err)) {
          return false;
        }
        gpu_cache.record_stat_path_hit();
        gpu_cache.record_d2d_hydration();
        out_end_pos = static_cast<int>(ce.end_pos);
        out_toks.assign(static_cast<size_t>(ce.end_pos), 0);
        out_swa_min_pos = ce.swa_min_pos;
        return true;
      }
      // Hydrated cache miss: evict unbacked path-metadata entries and fall back to full disk read.
      for (const auto &pk : pm_keys) gpu_cache.evict_path_meta(pk);
      gpu_cache.record_stat_path_miss();
    }
  }

  std::vector<VerifiedBundle> bundles;
  std::vector<BundleStatIdentity> stable_bids(specs.size());
  bundles.reserve(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    VerifiedBundle b;
    if (!load_and_verify_bundle(pol, specs[i], false, req_sys_sha, b, err, &stable_bids[i])) return false;
    if (mk_detect_format(b.blob.data(), b.blob.size()) != MK_FORMAT_MKKV) {
      err = "unsupported_mongrel_kv_architecture: Muse-Glimmer CUDA engine requires MKKV page";
      return false;
    }
    bundles.push_back(std::move(b));
  }

  std::vector<std::string> shas;
  std::vector<uint32_t> crcs, origs;
  shas.reserve(bundles.size());
  crcs.reserve(bundles.size());
  origs.reserve(bundles.size());
  for (const auto &b : bundles) {
    shas.push_back(b.sha256);
    crcs.push_back(b.crc32);
    origs.push_back((b.has_manifest && b.manifest.has_captured_token_origin) ? b.manifest.captured_token_origin : 0u);
  }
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

  const std::string cache_key = build_gl_cache_key(shas, crcs, origs);

  if (auto hit = gpu_cache.get(cache_key); hit.has_value() && !hit->is_fn && hit->gl && hit->gl->d_slab) {
    const auto &ce = *hit->gl;
    if (ce.end_pos > static_cast<uint32_t>(t.max_ctx)) {
      err = "invalid_mongrel_kv_page: MKKV exceeds max_ctx";
      return false;
    }
    if (!verify_salt(specs[0].tenant_id, start_pos, eff_sys, eff_fp, shas, req_salt, err)) return false;
    if (pages.size() < ce.need_pages) {
      err = "invalid_mongrel_kv_page: insufficient allocated CUDA GL pages";
      return false;
    }
    if (!scatter_gl_from_slab(t, slot, pages, ce, ce.d_slab.get(), cudaMemcpyDeviceToDevice, err)) {
      return false;
    }
    if (!strict_reverify) {
      for (size_t i = 0; i < specs.size(); ++i) {
        if (stable_bids[i].page.valid) {
          gpu_cache.put_path_meta(pm_keys[i], build_path_meta_entry(specs[i], stable_bids[i], bundles[i], MK_FORMAT_MKKV));
        }
      }
    }
    gpu_cache.record_d2d_hydration();
    out_end_pos = static_cast<int>(ce.end_pos);
    out_toks.assign(static_cast<size_t>(ce.end_pos), 0);
    out_swa_min_pos = ce.swa_min_pos;
    return true;
  }

  std::vector<mk_mkkv_page_t> parsed;
  struct Cleanup { std::vector<mk_mkkv_page_t> *v; ~Cleanup() { for (auto &p : *v) mk_mkkv_page_free(&p); } } cg{&parsed};
  parsed.reserve(specs.size());

  uint32_t cursor = start_pos;
  std::vector<uint16_t> common_lids;
  size_t total_global = 0u, total_swa = 0u;
  for (int l = 0; l < t.n_layers; ++l) { if (t.sidx[l] < 0) ++total_global; else ++total_swa; }
  size_t page_swa_cnt = 0u;

  for (size_t i = 0; i < specs.size(); ++i) {
    const auto &b = bundles[i];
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
  }
  if (!verify_salt(specs[0].tenant_id, start_pos, eff_sys, eff_fp, shas, req_salt, err)) return false;

  const size_t kpage_sz = static_cast<size_t>(t.kpage);
  const size_t need_pages = (static_cast<size_t>(cursor) + kpage_sz - 1u) / kpage_sz;
  if (pages.size() < need_pages) { err = "invalid_mongrel_kv_page: insufficient allocated CUDA GL pages"; return false; }

  const size_t kvc = static_cast<size_t>(t.hkv) * static_cast<size_t>(t.dh);
  const size_t page_elems = kpage_sz * kvc;

  auto entry = std::make_shared<CachedGlSlabEntry>();
  entry->need_pages = need_pages;
  entry->page_bytes = page_elems * 2u;
  entry->end_pos = cursor;
  entry->page_swa_cnt = page_swa_cnt;
  entry->swa_min_pos = (page_swa_cnt == 0u) ? static_cast<int>(cursor) : 0;
  entry->layers.resize(common_lids.size());

  size_t slab_cursor = 0u;
  auto alloc_span = [&](size_t bytes) -> size_t {
    const size_t off = align_up16(slab_cursor);
    slab_cursor = off + bytes;
    return off;
  };
  for (size_t idx = 0u; idx < common_lids.size(); ++idx) {
    const uint16_t lid = common_lids[idx];
    auto &sl = entry->layers[idx];
    sl.lid = lid;
    sl.is_swa = t.sidx[lid] >= 0;
    if (sl.is_swa) {
      if (!t.ringk || !t.ringv) continue;
      sl.active = true;
      sl.bytes = static_cast<size_t>(t.ring_cap) * kvc * 2u;
      sl.k_off = alloc_span(sl.bytes);
      sl.v_off = alloc_span(sl.bytes);
    } else {
      sl.active = true;
      sl.bytes = need_pages * entry->page_bytes;
      sl.k_off = alloc_span(sl.bytes);
      sl.v_off = alloc_span(sl.bytes);
    }
  }
  entry->slab_bytes = align_up16(slab_cursor);

  PinnedSlabLease pinned;
  if (!global_pinned_staging_slab().acquire(entry->slab_bytes, pinned, err)) return false;
  if (entry->slab_bytes > 0u) std::memset(pinned.ptr, 0, entry->slab_bytes);

  // Phase 1: direct wire -> BF16 parallel staging directly into the contiguous pinned host slab!
  if (!mk_accel::parallel_for(common_lids.size(), 16u, [&](size_t idx, std::string &lerr) -> bool {
        const auto &sl = entry->layers[idx];
        if (!sl.active) return true;
        auto *dst_k = reinterpret_cast<uint16_t *>(pinned.ptr + sl.k_off);
        auto *dst_v = reinterpret_cast<uint16_t *>(pinned.ptr + sl.v_off);
        if (sl.is_swa) {
          uint32_t wpos = start_pos;
          for (size_t pi = 0u; pi < parsed.size(); ++pi) {
            const auto &pg = parsed[pi];
            size_t li = 0u;
            while (li < pg.n_layers && pg.layers[li].layer_id != sl.lid) ++li;
            const auto &lv = pg.layers[li];
            const size_t total_el = static_cast<size_t>(pg.n_tokens) * kvc;
            for (uint32_t tt = 0u; tt < pg.n_tokens; ++tt) {
              const size_t rslot = static_cast<size_t>((wpos + tt) % static_cast<uint32_t>(t.ring_cap));
              const size_t elem_off = static_cast<size_t>(tt) * kvc;
              if (mk_accel::mkkv_dequant_range_to_bf16(
                      lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len,
                      static_cast<int>(lv.quant), total_el, elem_off, kvc, dst_k + rslot * kvc) != mk_accel::kWireOk ||
                  mk_accel::mkkv_dequant_range_to_bf16(
                      lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len,
                      static_cast<int>(lv.quant), total_el, elem_off, kvc, dst_v + rslot * kvc) != mk_accel::kWireOk) {
                lerr = "invalid_mongrel_kv_page: MKKV SWA direct BF16 dequantize failed";
                return false;
              }
            }
            wpos += pg.n_tokens;
          }
        } else {
          uint32_t wpos = start_pos;
          for (size_t pi = 0u; pi < parsed.size(); ++pi) {
            const auto &pg = parsed[pi];
            size_t li = 0u;
            while (li < pg.n_layers && pg.layers[li].layer_id != sl.lid) ++li;
            const auto &lv = pg.layers[li];
            const size_t n = static_cast<size_t>(pg.n_tokens) * kvc;
            if (mk_accel::mkkv_dequant_range_to_bf16(
                    lv.k_data, lv.k_data_len, lv.k_scales_f16, lv.k_scales_len,
                    static_cast<int>(lv.quant), n, 0u, n, dst_k + static_cast<size_t>(wpos) * kvc) != mk_accel::kWireOk ||
                mk_accel::mkkv_dequant_range_to_bf16(
                    lv.v_data, lv.v_data_len, lv.v_scales_f16, lv.v_scales_len,
                    static_cast<int>(lv.quant), n, 0u, n, dst_v + static_cast<size_t>(wpos) * kvc) != mk_accel::kWireOk) {
              lerr = "invalid_mongrel_kv_page: MKKV direct BF16 dequantize failed";
              return false;
            }
            wpos += pg.n_tokens;
          }
        }
        return true;
      }, err)) {
    return false;
  }

  // Phase 2: 1 single pinned H2D slab upload + GPU D2D scatter (when cacheable), or direct pinned H2D scatter.
  const bool want_cache =
      gpu_cache.max_entries() > 0u && gpu_cache.max_bytes() > 0u && entry->slab_bytes <= gpu_cache.max_bytes();
  if (want_cache) {
    entry->d_slab = alloc_device_slab(entry->slab_bytes, err);
    if (!entry->d_slab) return false;
    if (entry->slab_bytes > 0u &&
        cudaMemcpyAsync(entry->d_slab.get(), pinned.ptr, entry->slab_bytes, cudaMemcpyHostToDevice, t.st) != cudaSuccess) {
      err = "mongrel_kv_io_error: pinned slab cudaMemcpyAsync H2D failed";
      return false;
    }
    gpu_cache.record_pinned_h2d();
    if (!scatter_gl_from_slab(t, slot, pages, *entry, entry->d_slab.get(), cudaMemcpyDeviceToDevice, err)) {
      return false;
    }
    GpuHydratedEntry ge;
    ge.is_fn = false;
    ge.nbytes = entry->slab_bytes;
    ge.gl = entry;
    (void)gpu_cache.put(cache_key, std::move(ge));
    if (!strict_reverify) {
      for (size_t i = 0; i < specs.size(); ++i) {
        if (stable_bids[i].page.valid) {
          gpu_cache.put_path_meta(pm_keys[i], build_path_meta_entry(specs[i], stable_bids[i], bundles[i], MK_FORMAT_MKKV));
        }
      }
    }
  } else {
    gpu_cache.record_pinned_h2d();
    if (!scatter_gl_from_slab(t, slot, pages, *entry, pinned.ptr, cudaMemcpyHostToDevice, err)) {
      return false;
    }
  }

  out_end_pos = static_cast<int>(cursor);
  out_toks.assign(static_cast<size_t>(cursor), 0);
  out_swa_min_pos = entry->swa_min_pos;
  return true;
}

} // namespace inferd::cuda_mk
#endif

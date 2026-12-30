// Pure C++17/C++20 hardware-accelerated host primitives for inferd's opt-in MongrelKV v1/v2 backends
// (shared by Metal src/inferd_mongrelkv.h and CUDA engine/src/cuda_mongrelkv.h).
// Zero external dependencies, zero <mongrelkv.h> coupling, zero getenv calls, and strictly aliasing-/UB-safe.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if !defined(__CUDA_ARCH__)
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define INFERD_MK_X86_SIMD 1
#include <cpuid.h>
#include <immintrin.h>
#else
#define INFERD_MK_X86_SIMD 0
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__GNUC__) || defined(__clang__))
#define INFERD_MK_ARM64_SIMD 1
#include <arm_acle.h>
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#else
#define INFERD_MK_ARM64_SIMD 0
#endif
#else
#define INFERD_MK_X86_SIMD 0
#define INFERD_MK_ARM64_SIMD 0
#endif

namespace inferd::mk_accel {

constexpr size_t kSha256Bytes = 32u;
constexpr size_t kSha256HexLen = 64u;

// Wire quant discriminants matching <mongrelkv.h> without depending on it.
constexpr int kMkkvQuantBf16 = 0;
constexpr int kMkkvQuantInt8G32 = 1;
constexpr int kMkkvQuantInt4G32 = 2;

constexpr uint8_t kHybridKvF16 = 0u;
constexpr uint8_t kHybridKvQ8_0 = 1u;

// Wire validation status codes (mapped by callers to MK_ERR_* / ErrorKind).
constexpr int kWireOk = 0;
constexpr int kWireNonFinite = 1;
constexpr int kWireBadQuant = 2;
constexpr int kWireBadHeader = 3;

inline void secure_zero(void *ptr, size_t len) noexcept {
  if (!ptr || len == 0u) return;
  volatile uint8_t *p = static_cast<volatile uint8_t *>(ptr);
  for (size_t i = 0u; i < len; ++i) p[i] = 0u;
}

inline uint16_t read_u16_le(const uint8_t *p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u));
}

inline uint32_t read_u32_le(const uint8_t *p) noexcept {
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
         (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
#else
  uint32_t v = 0u;
  std::memcpy(&v, p, sizeof(v));
  return v;
#endif
}

inline int8_t u8_to_i8(uint8_t b) noexcept {
  return (b < 128u) ? static_cast<int8_t>(b) : static_cast<int8_t>(static_cast<int>(b) - 256);
}

inline bool is_little_endian() noexcept {
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  return true;
#elif defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
  return false;
#else
  const uint16_t v = 0x0001u;
  uint8_t b[2];
  std::memcpy(b, &v, 2u);
  return b[0] == 1u;
#endif
}

inline void hex_encode(const uint8_t *bytes, size_t len, char *out_hex) noexcept {
  static constexpr char kHex[16] = {'0', '1', '2', '3', '4', '5', '6', '7',
                                    '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'};
  for (size_t i = 0u; i < len; ++i) {
    out_hex[i * 2u] = kHex[(bytes[i] >> 4u) & 0x0Fu];
    out_hex[i * 2u + 1u] = kHex[bytes[i] & 0x0Fu];
  }
  out_hex[len * 2u] = '\0';
}

// ============================================================================
// Runtime CPU Feature Detection
// ============================================================================

namespace detail {

#if INFERD_MK_X86_SIMD
inline bool cpu_has_shani() noexcept {
  static const bool supported = []() noexcept -> bool {
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx)) return false;
    const bool has_ssse3 = (ecx & (1u << 9u)) != 0u;
    const bool has_sse41 = (ecx & (1u << 19u)) != 0u;
    if (!has_ssse3 || !has_sse41) return false;
    if (__get_cpuid_max(0u, nullptr) < 7u) return false;
    if (!__get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx)) return false;
    return (ebx & (1u << 29u)) != 0u;
  }();
  return supported;
}

inline bool cpu_has_pclmul_sse41() noexcept {
  static const bool supported = []() noexcept -> bool {
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx)) return false;
    const bool has_pclmul = (ecx & (1u << 1u)) != 0u;
    const bool has_sse41 = (ecx & (1u << 19u)) != 0u;
    return has_pclmul && has_sse41;
  }();
  return supported;
}

inline bool cpu_has_avx2_f16c() noexcept {
  static const bool supported = []() noexcept -> bool {
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    if (!__get_cpuid(1u, &eax, &ebx, &ecx, &edx)) return false;
    const bool has_osxsave = (ecx & (1u << 27u)) != 0u;
    const bool has_avx = (ecx & (1u << 28u)) != 0u;
    const bool has_f16c = (ecx & (1u << 29u)) != 0u;
    if (!has_osxsave || !has_avx || !has_f16c) return false;
    uint32_t xcr0_lo = 0u, xcr0_hi = 0u;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    if ((xcr0_lo & 0x6u) != 0x6u) return false;
    if (__get_cpuid_max(0u, nullptr) < 7u) return false;
    if (!__get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx)) return false;
    return (ebx & (1u << 5u)) != 0u;
  }();
  return supported;
}
#endif

#if INFERD_MK_ARM64_SIMD
inline bool cpu_has_arm64_sha2() noexcept {
  static const bool supported = []() noexcept -> bool {
#if defined(__ARM_FEATURE_SHA2)
    return true;
#elif defined(__linux__)
    return (::getauxval(AT_HWCAP) & (1UL << 6)) != 0UL;
#elif defined(__APPLE__)
    int val = 0;
    size_t len = sizeof(val);
    return ::sysctlbyname("hw.optional.arm.FEAT_SHA256", &val, &len, nullptr, 0u) == 0 && val != 0;
#else
    return false;
#endif
  }();
  return supported;
}

inline bool cpu_has_arm64_crc32() noexcept {
  static const bool supported = []() noexcept -> bool {
#if defined(__ARM_FEATURE_CRC32)
    return true;
#elif defined(__linux__)
    return (::getauxval(AT_HWCAP) & (1UL << 7)) != 0UL;
#elif defined(__APPLE__)
    int val = 0;
    size_t len = sizeof(val);
    return ::sysctlbyname("hw.optional.armv8_crc32", &val, &len, nullptr, 0u) == 0 && val != 0;
#else
    return false;
#endif
  }();
  return supported;
}
#endif

// ============================================================================
// FIPS 180-4 SHA-256 (x86_64 SHA-NI + ARM64 SHA2 + Scalar Fallback)
// ============================================================================

constexpr std::array<uint32_t, 64> kSha256K = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, unsigned int n) noexcept {
  return (x >> n) | (x << (32u - n));
}

inline void sha256_transform_scalar(uint32_t state[8], const uint8_t *blocks, size_t n_blocks) noexcept {
  for (size_t bi = 0u; bi < n_blocks; ++bi) {
    const uint8_t *blk = blocks + bi * 64u;
    uint32_t w[64];
    for (unsigned int i = 0u; i < 16u; ++i) {
      w[i] = (static_cast<uint32_t>(blk[i * 4u]) << 24u) |
             (static_cast<uint32_t>(blk[i * 4u + 1u]) << 16u) |
             (static_cast<uint32_t>(blk[i * 4u + 2u]) << 8u) |
             static_cast<uint32_t>(blk[i * 4u + 3u]);
    }
    for (unsigned int i = 16u; i < 64u; ++i) {
      const uint32_t s0 = rotr32(w[i - 15u], 7u) ^ rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
      const uint32_t s1 = rotr32(w[i - 2u], 17u) ^ rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
      w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (unsigned int i = 0u; i < 64u; ++i) {
      const uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
      const uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
  }
}

#if INFERD_MK_X86_SIMD
__attribute__((target("sha,sse4.1,ssse3")))
inline void sha256_transform_shani(uint32_t state[8], const uint8_t *blocks, size_t n_blocks) noexcept {
  const __m128i shuf_mask = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
  __m128i state0 = _mm_set_epi32(static_cast<int>(state[0]), static_cast<int>(state[1]),
                                 static_cast<int>(state[4]), static_cast<int>(state[5]));
  __m128i state1 = _mm_set_epi32(static_cast<int>(state[2]), static_cast<int>(state[3]),
                                 static_cast<int>(state[6]), static_cast<int>(state[7]));

#define INFERD_SHANI_4R(m, k_idx)                                                                   \
  do {                                                                                              \
    __m128i _m = _mm_add_epi32(                                                                     \
        (m), _mm_loadu_si128(reinterpret_cast<const __m128i *>(&kSha256K[(k_idx)])));               \
    state1 = _mm_sha256rnds2_epu32(state1, state0, _m);                                             \
    _m = _mm_shuffle_epi32(_m, 0x0E);                                                               \
    state0 = _mm_sha256rnds2_epu32(state0, state1, _m);                                             \
  } while (false)

#define INFERD_SHANI_NEXT(m0, m1, m2, m3)                                                           \
  do {                                                                                              \
    (m0) = _mm_sha256msg1_epu32((m0), (m1));                                                        \
    (m0) = _mm_add_epi32((m0), _mm_alignr_epi8((m3), (m2), 4));                                     \
    (m0) = _mm_sha256msg2_epu32((m0), (m3));                                                        \
  } while (false)

  for (size_t bi = 0u; bi < n_blocks; ++bi) {
    const uint8_t *blk = blocks + bi * 64u;
    const __m128i abef_save = state0;
    const __m128i cdgh_save = state1;
    __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(blk + 0u)), shuf_mask);
    __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(blk + 16u)), shuf_mask);
    __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(blk + 32u)), shuf_mask);
    __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(blk + 48u)), shuf_mask);

    INFERD_SHANI_4R(msg0, 0u);  INFERD_SHANI_NEXT(msg0, msg1, msg2, msg3);
    INFERD_SHANI_4R(msg1, 4u);  INFERD_SHANI_NEXT(msg1, msg2, msg3, msg0);
    INFERD_SHANI_4R(msg2, 8u);  INFERD_SHANI_NEXT(msg2, msg3, msg0, msg1);
    INFERD_SHANI_4R(msg3, 12u); INFERD_SHANI_NEXT(msg3, msg0, msg1, msg2);

    INFERD_SHANI_4R(msg0, 16u); INFERD_SHANI_NEXT(msg0, msg1, msg2, msg3);
    INFERD_SHANI_4R(msg1, 20u); INFERD_SHANI_NEXT(msg1, msg2, msg3, msg0);
    INFERD_SHANI_4R(msg2, 24u); INFERD_SHANI_NEXT(msg2, msg3, msg0, msg1);
    INFERD_SHANI_4R(msg3, 28u); INFERD_SHANI_NEXT(msg3, msg0, msg1, msg2);

    INFERD_SHANI_4R(msg0, 32u); INFERD_SHANI_NEXT(msg0, msg1, msg2, msg3);
    INFERD_SHANI_4R(msg1, 36u); INFERD_SHANI_NEXT(msg1, msg2, msg3, msg0);
    INFERD_SHANI_4R(msg2, 40u); INFERD_SHANI_NEXT(msg2, msg3, msg0, msg1);
    INFERD_SHANI_4R(msg3, 44u); INFERD_SHANI_NEXT(msg3, msg0, msg1, msg2);

    INFERD_SHANI_4R(msg0, 48u);
    INFERD_SHANI_4R(msg1, 52u);
    INFERD_SHANI_4R(msg2, 56u);
    INFERD_SHANI_4R(msg3, 60u);

    state0 = _mm_add_epi32(state0, abef_save);
    state1 = _mm_add_epi32(state1, cdgh_save);
  }
#undef INFERD_SHANI_NEXT
#undef INFERD_SHANI_4R

  alignas(16) uint32_t s0[4], s1[4];
  _mm_store_si128(reinterpret_cast<__m128i *>(s0), state0);
  _mm_store_si128(reinterpret_cast<__m128i *>(s1), state1);
  state[0] = s0[3]; state[1] = s0[2]; state[2] = s1[3]; state[3] = s1[2];
  state[4] = s0[1]; state[5] = s0[0]; state[6] = s1[1]; state[7] = s1[0];
}
#endif

#if INFERD_MK_ARM64_SIMD
__attribute__((target("+crypto")))
inline void sha256_transform_arm64(uint32_t state[8], const uint8_t *blocks, size_t n_blocks) noexcept {
  uint32x4_t s0 = vld1q_u32(&state[0]);
  uint32x4_t s1 = vld1q_u32(&state[4]);

#define INFERD_ARM_4R(m, k_idx)                                                                     \
  do {                                                                                              \
    const uint32x4_t _t = vaddq_u32((m), vld1q_u32(&kSha256K[(k_idx)]));                            \
    const uint32x4_t _s0 = s0;                                                                      \
    s0 = vsha256hq_u32(s0, s1, _t);                                                                 \
    s1 = vsha256h2q_u32(s1, _s0, _t);                                                               \
  } while (false)

#define INFERD_ARM_NEXT(m0, m1, m2, m3)                                                             \
  do { (m0) = vsha256su1q_u32(vsha256su0q_u32((m0), (m1)), (m2), (m3)); } while (false)

  for (size_t bi = 0u; bi < n_blocks; ++bi) {
    const uint8_t *blk = blocks + bi * 64u;
    const uint32x4_t a0 = s0;
    const uint32x4_t a1 = s1;
    uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 0u)));
    uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16u)));
    uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32u)));
    uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48u)));

    INFERD_ARM_4R(m0, 0u);  INFERD_ARM_NEXT(m0, m1, m2, m3);
    INFERD_ARM_4R(m1, 4u);  INFERD_ARM_NEXT(m1, m2, m3, m0);
    INFERD_ARM_4R(m2, 8u);  INFERD_ARM_NEXT(m2, m3, m0, m1);
    INFERD_ARM_4R(m3, 12u); INFERD_ARM_NEXT(m3, m0, m1, m2);

    INFERD_ARM_4R(m0, 16u); INFERD_ARM_NEXT(m0, m1, m2, m3);
    INFERD_ARM_4R(m1, 20u); INFERD_ARM_NEXT(m1, m2, m3, m0);
    INFERD_ARM_4R(m2, 24u); INFERD_ARM_NEXT(m2, m3, m0, m1);
    INFERD_ARM_4R(m3, 28u); INFERD_ARM_NEXT(m3, m0, m1, m2);

    INFERD_ARM_4R(m0, 32u); INFERD_ARM_NEXT(m0, m1, m2, m3);
    INFERD_ARM_4R(m1, 36u); INFERD_ARM_NEXT(m1, m2, m3, m0);
    INFERD_ARM_4R(m2, 40u); INFERD_ARM_NEXT(m2, m3, m0, m1);
    INFERD_ARM_4R(m3, 44u); INFERD_ARM_NEXT(m3, m0, m1, m2);

    INFERD_ARM_4R(m0, 48u);
    INFERD_ARM_4R(m1, 52u);
    INFERD_ARM_4R(m2, 56u);
    INFERD_ARM_4R(m3, 60u);

    s0 = vaddq_u32(s0, a0);
    s1 = vaddq_u32(s1, a1);
  }
#undef INFERD_ARM_NEXT
#undef INFERD_ARM_4R

  vst1q_u32(&state[0], s0);
  vst1q_u32(&state[4], s1);
}
#endif

using Sha256TransformFn = void (*)(uint32_t[8], const uint8_t *, size_t) noexcept;

inline Sha256TransformFn select_sha256_transform() noexcept {
#if INFERD_MK_X86_SIMD
  return cpu_has_shani() ? &sha256_transform_shani : &sha256_transform_scalar;
#elif INFERD_MK_ARM64_SIMD
  return cpu_has_arm64_sha2() ? &sha256_transform_arm64 : &sha256_transform_scalar;
#else
  return &sha256_transform_scalar;
#endif
}

// ============================================================================
// IEEE 802.3 CRC32 (0xEDB88320): PCLMULQDQ + ARM64 HW + Slicing-by-8
// ============================================================================

constexpr std::array<std::array<uint32_t, 256>, 8> make_crc32_tables() noexcept {
  std::array<std::array<uint32_t, 256>, 8> tbl{};
  for (uint32_t i = 0u; i < 256u; ++i) {
    uint32_t c = i;
    for (int b = 0; b < 8; ++b) {
      c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
    }
    tbl[0][i] = c;
  }
  for (size_t t = 1u; t < 8u; ++t) {
    for (uint32_t i = 0u; i < 256u; ++i) {
      const uint32_t prev = tbl[t - 1u][i];
      tbl[t][i] = (prev >> 8u) ^ tbl[0][prev & 0xFFu];
    }
  }
  return tbl;
}

inline constexpr auto kCrc32Tables = make_crc32_tables();

inline uint32_t crc32_slicing8_update_impl(uint32_t crc, const uint8_t *data, size_t len) noexcept {
  if (!data || len == 0u) return crc;
  uint32_t c = crc ^ 0xFFFFFFFFu;
  const uint8_t *p = data;
  while (len >= 8u) {
    const uint32_t lo = read_u32_le(p) ^ c;
    const uint32_t hi = read_u32_le(p + 4u);
    c = kCrc32Tables[7][lo & 0xFFu] ^
        kCrc32Tables[6][(lo >> 8u) & 0xFFu] ^
        kCrc32Tables[5][(lo >> 16u) & 0xFFu] ^
        kCrc32Tables[4][(lo >> 24u) & 0xFFu] ^
        kCrc32Tables[3][hi & 0xFFu] ^
        kCrc32Tables[2][(hi >> 8u) & 0xFFu] ^
        kCrc32Tables[1][(hi >> 16u) & 0xFFu] ^
        kCrc32Tables[0][(hi >> 24u) & 0xFFu];
    p += 8u;
    len -= 8u;
  }
  while (len > 0u) {
    c = (c >> 8u) ^ kCrc32Tables[0][(c ^ static_cast<uint32_t>(*p)) & 0xFFu];
    ++p;
    --len;
  }
  return c ^ 0xFFFFFFFFu;
}

#if INFERD_MK_X86_SIMD
__attribute__((target("pclmul,sse4.1")))
inline uint32_t crc32_pclmul_update_impl(uint32_t crc, const uint8_t *data, size_t len) noexcept {
  if (!data || len == 0u) return crc;
  if (len < 64u) return crc32_slicing8_update_impl(crc, data, len);

  // Reflected IEEE 802.3 CRC32 (poly 0x104C11DB7 / reflected 0xEDB88320) folding constants:
  // k1 = bitrev32(x^544 mod P) << 1 = 0x154442bd4, k2 = bitrev32(x^480 mod P) << 1 = 0x1c6e41596
  // k3 = bitrev32(x^160 mod P) << 1 = 0x1751997d0, k4 = bitrev32(x^96  mod P) << 1 = 0x0ccaa009e
  // k5 = bitrev32(x^64  mod P) << 1 = 0x163cd6124
  // mu = bitrev33(floor(x^64 / P))  = 0x1f7011641, p_ref = bitrev33(P) = 0x1db710641
  const __m128i k12 = _mm_set_epi64x(0x1c6e41596LL, 0x154442bd4LL);
  const __m128i k34 = _mm_set_epi64x(0x0ccaa009eLL, 0x1751997d0LL);
  const __m128i k5 = _mm_set_epi64x(0LL, 0x163cd6124LL);
  const __m128i mup = _mm_set_epi64x(0x1db710641LL, 0x1f7011641LL);
  const __m128i mask32 = _mm_set_epi32(0, 0, 0, -1);

  const uint32_t c_init = crc ^ 0xFFFFFFFFu;
  __m128i x0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 0u)),
                             _mm_cvtsi32_si128(static_cast<int>(c_init)));
  __m128i x1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 16u));
  __m128i x2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 32u));
  __m128i x3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 48u));
  const uint8_t *p = data + 64u;
  size_t rem = len - 64u;

  while (rem >= 64u) {
    const __m128i y0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 0u));
    const __m128i y1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 16u));
    const __m128i y2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 32u));
    const __m128i y3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 48u));
    x0 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x0, k12, 0x00), _mm_clmulepi64_si128(x0, k12, 0x11)), y0);
    x1 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x1, k12, 0x00), _mm_clmulepi64_si128(x1, k12, 0x11)), y1);
    x2 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x2, k12, 0x00), _mm_clmulepi64_si128(x2, k12, 0x11)), y2);
    x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x3, k12, 0x00), _mm_clmulepi64_si128(x3, k12, 0x11)), y3);
    p += 64u;
    rem -= 64u;
  }

  // Fold 4 x 128-bit lanes -> 1 x 128-bit lane.
  x1 = _mm_xor_si128(x1, _mm_xor_si128(_mm_clmulepi64_si128(x0, k34, 0x00), _mm_clmulepi64_si128(x0, k34, 0x11)));
  x2 = _mm_xor_si128(x2, _mm_xor_si128(_mm_clmulepi64_si128(x1, k34, 0x00), _mm_clmulepi64_si128(x1, k34, 0x11)));
  x3 = _mm_xor_si128(x3, _mm_xor_si128(_mm_clmulepi64_si128(x2, k34, 0x00), _mm_clmulepi64_si128(x2, k34, 0x11)));

  while (rem >= 16u) {
    const __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(x3, k34, 0x00), _mm_clmulepi64_si128(x3, k34, 0x11)), y);
    p += 16u;
    rem -= 16u;
  }

  // Fold 128 -> 64 -> 32 bits via Barrett reduction.
  __m128i t = _mm_xor_si128(_mm_clmulepi64_si128(x3, k34, 0x10), _mm_srli_si128(x3, 8));
  t = _mm_xor_si128(_mm_clmulepi64_si128(_mm_and_si128(t, mask32), k5, 0x00), _mm_srli_si128(t, 4));
  const __m128i q = _mm_and_si128(_mm_clmulepi64_si128(_mm_and_si128(t, mask32), mup, 0x00), mask32);
  const __m128i res = _mm_xor_si128(t, _mm_clmulepi64_si128(q, mup, 0x10));
  const uint32_t out_crc = static_cast<uint32_t>(_mm_extract_epi32(res, 1)) ^ 0xFFFFFFFFu;
  return rem > 0u ? crc32_slicing8_update_impl(out_crc, p, rem) : out_crc;
}
#endif

#if INFERD_MK_ARM64_SIMD
__attribute__((target("+crc")))
inline uint32_t crc32_arm64_update_impl(uint32_t crc, const uint8_t *data, size_t len) noexcept {
  if (!data || len == 0u) return crc;
  uint32_t c = crc ^ 0xFFFFFFFFu;
  const uint8_t *p = data;
  while (len >= 8u) {
    uint64_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    c = __crc32d(c, v);
    p += 8u;
    len -= 8u;
  }
  if (len >= 4u) {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    c = __crc32w(c, v);
    p += 4u;
    len -= 4u;
  }
  while (len > 0u) {
    c = __crc32b(c, *p++);
    --len;
  }
  return c ^ 0xFFFFFFFFu;
}
#endif

inline thread_local bool g_in_worker = false;

struct WorkerScopeGuard final {
  bool prev;
  WorkerScopeGuard() noexcept : prev(g_in_worker) { g_in_worker = true; }
  ~WorkerScopeGuard() { g_in_worker = prev; }
  WorkerScopeGuard(const WorkerScopeGuard &) = delete;
  WorkerScopeGuard &operator=(const WorkerScopeGuard &) = delete;
};

struct JoinAll final {
  std::vector<std::thread> threads;
  ~JoinAll() {
    for (std::thread &t : threads) {
      if (t.joinable()) t.join();
    }
  }
  JoinAll() = default;
  JoinAll(const JoinAll &) = delete;
  JoinAll &operator=(const JoinAll &) = delete;
};

} // namespace detail

// ============================================================================
// Public SHA-256, HMAC-SHA256, Combined Checksum & CRC32 APIs
// ============================================================================

inline bool sha256_hw_available() noexcept {
#if INFERD_MK_X86_SIMD
  return detail::cpu_has_shani();
#elif INFERD_MK_ARM64_SIMD
  return detail::cpu_has_arm64_sha2();
#else
  return false;
#endif
}

inline bool crc32_hw_available() noexcept {
#if INFERD_MK_X86_SIMD
  return detail::cpu_has_pclmul_sse41();
#elif INFERD_MK_ARM64_SIMD
  return detail::cpu_has_arm64_crc32();
#else
  return false;
#endif
}

struct Sha256Ctx final {
  uint32_t state[8];
  uint64_t total_bits;
  uint8_t buf[64];
  size_t buf_len;
};

inline void sha256_init(Sha256Ctx &ctx) noexcept {
  ctx.state[0] = 0x6a09e667u;
  ctx.state[1] = 0xbb67ae85u;
  ctx.state[2] = 0x3c6ef372u;
  ctx.state[3] = 0xa54ff53au;
  ctx.state[4] = 0x510e527fu;
  ctx.state[5] = 0x9b05688cu;
  ctx.state[6] = 0x1f83d9abu;
  ctx.state[7] = 0x5be0cd19u;
  ctx.total_bits = 0u;
  ctx.buf_len = 0u;
}

inline void sha256_update_with(Sha256Ctx &ctx, const uint8_t *data, size_t len,
                               detail::Sha256TransformFn xform) noexcept {
  if (!data || len == 0u) return;
  ctx.total_bits += static_cast<uint64_t>(len) * 8u;
  size_t off = 0u;
  if (ctx.buf_len > 0u) {
    const size_t need = 64u - ctx.buf_len;
    const size_t take = std::min(len, need);
    std::memcpy(ctx.buf + ctx.buf_len, data, take);
    ctx.buf_len += take;
    off += take;
    if (ctx.buf_len == 64u) {
      xform(ctx.state, ctx.buf, 1u);
      ctx.buf_len = 0u;
    }
  }
  const size_t rem = len - off;
  const size_t n_blocks = rem / 64u;
  if (n_blocks > 0u) {
    xform(ctx.state, data + off, n_blocks);
    off += n_blocks * 64u;
  }
  if (off < len) {
    ctx.buf_len = len - off;
    std::memcpy(ctx.buf, data + off, ctx.buf_len);
  }
}

inline void sha256_final_with(Sha256Ctx &ctx, uint8_t out_digest[kSha256Bytes],
                              detail::Sha256TransformFn xform) noexcept {
  ctx.buf[ctx.buf_len++] = 0x80u;
  if (ctx.buf_len > 56u) {
    std::memset(ctx.buf + ctx.buf_len, 0, 64u - ctx.buf_len);
    xform(ctx.state, ctx.buf, 1u);
    ctx.buf_len = 0u;
  }
  std::memset(ctx.buf + ctx.buf_len, 0, 56u - ctx.buf_len);
  for (unsigned int i = 0u; i < 8u; ++i) {
    ctx.buf[56u + i] = static_cast<uint8_t>((ctx.total_bits >> ((7u - i) * 8u)) & 0xFFu);
  }
  xform(ctx.state, ctx.buf, 1u);
  for (unsigned int i = 0u; i < 8u; ++i) {
    out_digest[i * 4u + 0u] = static_cast<uint8_t>((ctx.state[i] >> 24u) & 0xFFu);
    out_digest[i * 4u + 1u] = static_cast<uint8_t>((ctx.state[i] >> 16u) & 0xFFu);
    out_digest[i * 4u + 2u] = static_cast<uint8_t>((ctx.state[i] >> 8u) & 0xFFu);
    out_digest[i * 4u + 3u] = static_cast<uint8_t>(ctx.state[i] & 0xFFu);
  }
  secure_zero(&ctx, sizeof(ctx));
}

inline void sha256_update(Sha256Ctx &ctx, const uint8_t *data, size_t len) noexcept {
  sha256_update_with(ctx, data, len, detail::select_sha256_transform());
}

inline void sha256_final(Sha256Ctx &ctx, uint8_t out_digest[kSha256Bytes]) noexcept {
  sha256_final_with(ctx, out_digest, detail::select_sha256_transform());
}

inline void sha256(const uint8_t *data, size_t len, uint8_t out_digest[kSha256Bytes]) noexcept {
  Sha256Ctx ctx{};
  sha256_init(ctx);
  const auto xform = detail::select_sha256_transform();
  sha256_update_with(ctx, data, len, xform);
  sha256_final_with(ctx, out_digest, xform);
}

inline void sha256_scalar(const uint8_t *data, size_t len, uint8_t out_digest[kSha256Bytes]) noexcept {
  Sha256Ctx ctx{};
  sha256_init(ctx);
  sha256_update_with(ctx, data, len, &detail::sha256_transform_scalar);
  sha256_final_with(ctx, out_digest, &detail::sha256_transform_scalar);
}

inline std::string sha256_hex(const uint8_t *data, size_t len) {
  uint8_t dig[kSha256Bytes];
  sha256(data, len, dig);
  char hex[kSha256HexLen + 1u];
  hex_encode(dig, kSha256Bytes, hex);
  return std::string(hex, kSha256HexLen);
}

inline bool hmac_sha256(const uint8_t *key, size_t key_len,
                        const uint8_t *msg, size_t msg_len,
                        uint8_t out_mac[kSha256Bytes]) noexcept {
  if (!key || key_len == 0u || !out_mac || (!msg && msg_len > 0u)) return false;
  uint8_t k_block[64] = {};
  uint8_t ipad[64];
  uint8_t opad[64];
  uint8_t inner[kSha256Bytes];
  if (key_len > 64u) {
    sha256(key, key_len, k_block);
  } else {
    std::memcpy(k_block, key, key_len);
  }
  for (size_t i = 0u; i < 64u; ++i) {
    ipad[i] = static_cast<uint8_t>(k_block[i] ^ 0x36u);
    opad[i] = static_cast<uint8_t>(k_block[i] ^ 0x5Cu);
  }
  const auto xform = detail::select_sha256_transform();
  Sha256Ctx ctx{};
  sha256_init(ctx);
  sha256_update_with(ctx, ipad, sizeof(ipad), xform);
  if (msg_len > 0u) sha256_update_with(ctx, msg, msg_len, xform);
  sha256_final_with(ctx, inner, xform);

  sha256_init(ctx);
  sha256_update_with(ctx, opad, sizeof(opad), xform);
  sha256_update_with(ctx, inner, sizeof(inner), xform);
  sha256_final_with(ctx, out_mac, xform);

  secure_zero(k_block, sizeof(k_block));
  secure_zero(ipad, sizeof(ipad));
  secure_zero(opad, sizeof(opad));
  secure_zero(inner, sizeof(inner));
  return true;
}

inline bool combined_page_checksum(const uint8_t *raw, size_t raw_len,
                                   const uint8_t *page, size_t page_len,
                                   uint8_t out_digest[kSha256Bytes]) noexcept {
  if (!out_digest || (!raw && raw_len > 0u) || (!page && page_len > 0u)) return false;
  const uint8_t sep = (page != nullptr) ? 0x01u : 0x00u;
  const auto xform = detail::select_sha256_transform();
  Sha256Ctx ctx{};
  sha256_init(ctx);
  if (raw && raw_len > 0u) sha256_update_with(ctx, raw, raw_len, xform);
  sha256_update_with(ctx, &sep, 1u, xform);
  if (page && page_len > 0u) sha256_update_with(ctx, page, page_len, xform);
  sha256_final_with(ctx, out_digest, xform);
  return true;
}

inline uint32_t crc32_slicing8_update(uint32_t crc, const uint8_t *data, size_t len) noexcept {
  return detail::crc32_slicing8_update_impl(crc, data, len);
}

inline uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len) noexcept {
#if INFERD_MK_X86_SIMD
  if (detail::cpu_has_pclmul_sse41()) {
    return detail::crc32_pclmul_update_impl(crc, data, len);
  }
#elif INFERD_MK_ARM64_SIMD
  if (detail::cpu_has_arm64_crc32()) {
    return detail::crc32_arm64_update_impl(crc, data, len);
  }
#endif
  return detail::crc32_slicing8_update_impl(crc, data, len);
}

inline uint32_t crc32(const uint8_t *data, size_t len) noexcept {
  return crc32_update(0u, data, len);
}

// Computes SHA-256 (always) and optionally CRC32; overlaps both across 2 threads for >= 1 MiB blobs.
inline void parallel_hash_and_crc32(const uint8_t *data, size_t len, bool need_crc,
                                    uint8_t out_sha256[kSha256Bytes], uint32_t &out_crc32) noexcept {
  if (!need_crc) {
    sha256(data, len, out_sha256);
    out_crc32 = 0u;
    return;
  }
  constexpr size_t kOverlapThreshold = 1024u * 1024u;
  if (len >= kOverlapThreshold && !detail::g_in_worker) {
    detail::JoinAll pool;
    bool spawned = false;
    try {
      pool.threads.emplace_back([&]() noexcept {
        detail::WorkerScopeGuard guard;
        out_crc32 = crc32(data, len);
      });
      spawned = true;
    } catch (...) {
      spawned = false;
    }
    sha256(data, len, out_sha256);
    if (!spawned) {
      out_crc32 = crc32(data, len);
    }
    return;
  }
  sha256(data, len, out_sha256);
  out_crc32 = crc32(data, len);
}

// ============================================================================
// Exception-Safe RAII Parallel Loops (JoinAll)
// ============================================================================

inline size_t default_worker_count(size_t items, size_t max_threads = 16u) noexcept {
  if (items <= 1u || max_threads <= 1u || detail::g_in_worker) return 1u;
  unsigned int hw = std::thread::hardware_concurrency();
  if (hw == 0u) hw = 4u;
  const size_t cap = std::min<size_t>({static_cast<size_t>(hw), max_threads, static_cast<size_t>(16u)});
  return std::min(items, cap);
}

// Runs `fn(size_t idx, std::string &local_err) -> bool` for idx in [0, count).
template <typename Fn>
inline bool parallel_for(size_t count, size_t max_threads, Fn &&fn, std::string &err) {
  if (count == 0u) return true;
  const size_t n_threads = default_worker_count(count, max_threads);
  if (n_threads <= 1u) {
    for (size_t i = 0u; i < count; ++i) {
      if (!fn(i, err)) return false;
    }
    return true;
  }

  std::atomic<size_t> next{0u};
  std::atomic<bool> failed{false};
  std::mutex err_mu;
  std::string first_err;

  auto record_err = [&](std::string &&msg) {
    bool expected = false;
    if (failed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
      std::lock_guard<std::mutex> lk(err_mu);
      first_err = msg.empty() ? "mongrelkv: parallel worker failed" : std::move(msg);
    }
  };

  auto worker = [&]() {
    detail::WorkerScopeGuard guard;
    std::string local_err;
    try {
      while (!failed.load(std::memory_order_acquire)) {
        const size_t idx = next.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= count) break;
        local_err.clear();
        if (!fn(idx, local_err)) {
          record_err(std::move(local_err));
          break;
        }
      }
    } catch (const std::exception &ex) {
      record_err(std::string("mongrelkv: worker exception: ") + ex.what());
    } catch (...) {
      record_err("mongrelkv: unknown worker exception");
    }
  };

  {
    detail::JoinAll pool;
    pool.threads.reserve(n_threads - 1u);
    for (size_t t = 0u; t + 1u < n_threads; ++t) {
      try {
        pool.threads.emplace_back(worker);
      } catch (...) {
        break;
      }
    }
    worker();
  }

  if (failed.load(std::memory_order_acquire)) {
    err = std::move(first_err);
    return false;
  }
  return true;
}

// Runs throwing `fn(size_t idx)` for idx in [0, count); rethrows the first worker exception after joining all threads.
template <typename Fn>
inline void parallel_for_throwing(size_t count, size_t max_threads, Fn &&fn) {
  if (count == 0u) return;
  const size_t n_threads = default_worker_count(count, max_threads);
  if (n_threads <= 1u) {
    for (size_t i = 0u; i < count; ++i) fn(i);
    return;
  }

  std::atomic<size_t> next{0u};
  std::atomic<bool> failed{false};
  std::mutex exc_mu;
  std::exception_ptr first_exc;

  auto worker = [&]() {
    detail::WorkerScopeGuard guard;
    try {
      while (!failed.load(std::memory_order_acquire)) {
        const size_t idx = next.fetch_add(1u, std::memory_order_relaxed);
        if (idx >= count) break;
        fn(idx);
      }
    } catch (...) {
      bool expected = false;
      if (failed.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        std::lock_guard<std::mutex> lk(exc_mu);
        first_exc = std::current_exception();
      }
    }
  };

  {
    detail::JoinAll pool;
    pool.threads.reserve(n_threads - 1u);
    for (size_t t = 0u; t + 1u < n_threads; ++t) {
      try {
        pool.threads.emplace_back(worker);
      } catch (...) {
        break;
      }
    }
    worker();
  }

  if (first_exc) std::rethrow_exception(first_exc);
}

// ============================================================================
// Fast Bit-Exact IEEE-754 FP16 / BF16 Conversions & Direct Wire Decoders
// ============================================================================

inline bool f16_to_f32_finite(uint16_t h, float &out) noexcept {
  if ((h & 0x7C00u) == 0x7C00u) return false;
  const uint32_t sign = static_cast<uint32_t>(h >> 15u) << 31u;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1Fu;
  const uint32_t frac = static_cast<uint32_t>(h) & 0x03FFu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (frac == 0u) {
      bits = sign;
    } else {
      uint32_t e = 0u;
      uint32_t fl = frac;
      while ((fl & 0x0400u) == 0u) {
        fl <<= 1u;
        ++e;
      }
      fl &= 0x03FFu;
      bits = sign | ((127u - 15u + 1u - e) << 23u) | (fl << 13u);
    }
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
  }
  std::memcpy(&out, &bits, sizeof(out));
  return true;
}

inline bool bf16_to_f32_finite(uint16_t b, float &out) noexcept {
  if ((b & 0x7F80u) == 0x7F80u) return false;
  const uint32_t bits = static_cast<uint32_t>(b) << 16u;
  std::memcpy(&out, &bits, sizeof(out));
  return true;
}

inline bool f32_to_bf16_finite(float val, uint16_t &out) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &val, sizeof(u));
  if ((u & 0x7F800000u) == 0x7F800000u) return false;
  const uint32_t rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
  const uint16_t bits = static_cast<uint16_t>((u + rounding_bias) >> 16u);
  if ((bits & 0x7F80u) == 0x7F80u) return false;
  out = bits;
  return true;
}

#if INFERD_MK_X86_SIMD
__attribute__((target("avx2")))
inline bool narrow_f32_to_bf16_avx2(const float *src, size_t n, uint16_t *dst) noexcept {
  const __m256i exp_mask = _mm256_set1_epi32(0x7F800000);
  const __m256i round_base = _mm256_set1_epi32(0x7FFF);
  const __m256i one = _mm256_set1_epi32(1);
  size_t i = 0u;
  for (; i + 8u <= n; i += 8u) {
    const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i));
    const __m256i is_nonfin = _mm256_cmpeq_epi32(_mm256_and_si256(u, exp_mask), exp_mask);
    if (_mm256_movemask_epi8(is_nonfin) != 0) return false;
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), one);
    const __m256i rounded = _mm256_add_epi32(u, _mm256_add_epi32(round_base, lsb));
    const __m256i overflowed = _mm256_cmpeq_epi32(_mm256_and_si256(rounded, exp_mask), exp_mask);
    if (_mm256_movemask_epi8(overflowed) != 0) return false;
    const __m256i hi16 = _mm256_srli_epi32(rounded, 16);
    const __m128i lo = _mm256_castsi256_si128(hi16);
    const __m128i hi = _mm256_extracti128_si256(hi16, 1);
    const __m128i packed = _mm_packus_epi32(lo, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), packed);
  }
  for (; i < n; ++i) {
    if (!f32_to_bf16_finite(src[i], dst[i])) return false;
  }
  return true;
}

__attribute__((target("avx2,f16c")))
inline bool f16_bytes_to_bf16_avx2(const uint8_t *src_f16_le, size_t n, uint16_t *dst) noexcept {
  const __m128i f16_exp = _mm_set1_epi16(0x7C00);
  const __m256i round_base = _mm256_set1_epi32(0x7FFF);
  const __m256i one = _mm256_set1_epi32(1);
  size_t i = 0u;
  for (; i + 8u <= n; i += 8u) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src_f16_le + i * 2u));
    const __m128i nonfin = _mm_cmpeq_epi16(_mm_and_si128(h, f16_exp), f16_exp);
    if (_mm_movemask_epi8(nonfin) != 0) return false;
    const __m256 f = _mm256_cvtph_ps(h);
    const __m256i u = _mm256_castps_si256(f);
    const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), one);
    const __m256i rounded = _mm256_add_epi32(u, _mm256_add_epi32(round_base, lsb));
    const __m256i hi16 = _mm256_srli_epi32(rounded, 16);
    const __m128i packed = _mm_packus_epi32(_mm256_castsi256_si128(hi16), _mm256_extracti128_si256(hi16, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), packed);
  }
  for (; i < n; ++i) {
    float f = 0.0f;
    if (!f16_to_f32_finite(read_u16_le(src_f16_le + i * 2u), f)) return false;
    if (!f32_to_bf16_finite(f, dst[i])) return false;
  }
  return true;
}

__attribute__((target("avx2,f16c")))
inline bool f16_bytes_to_f32_avx2(const uint8_t *src_f16_le, size_t n, float *dst) noexcept {
  const __m128i f16_exp = _mm_set1_epi16(0x7C00);
  size_t i = 0u;
  for (; i + 8u <= n; i += 8u) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src_f16_le + i * 2u));
    const __m128i nonfin = _mm_cmpeq_epi16(_mm_and_si128(h, f16_exp), f16_exp);
    if (_mm_movemask_epi8(nonfin) != 0) return false;
    _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
  }
  for (; i < n; ++i) {
    if (!f16_to_f32_finite(read_u16_le(src_f16_le + i * 2u), dst[i])) return false;
  }
  return true;
}
#endif

// Zero-allocation bulk FP32 -> BF16 narrowing (bit-exact with mk_f32_to_bf16_finite).
inline bool narrow_f32_to_bf16_into(const float *src, size_t n, uint16_t *dst) noexcept {
  if (n == 0u) return true;
#if INFERD_MK_X86_SIMD
  if (n >= 16u && detail::cpu_has_avx2_f16c()) {
    return narrow_f32_to_bf16_avx2(src, n, dst);
  }
#endif
  for (size_t i = 0u; i < n; ++i) {
    if (!f32_to_bf16_finite(src[i], dst[i])) return false;
  }
  return true;
}

inline bool f16_bytes_to_bf16_into(const uint8_t *src_f16_le, size_t n, uint16_t *dst) noexcept {
  if (n == 0u) return true;
#if INFERD_MK_X86_SIMD
  if (n >= 16u && detail::cpu_has_avx2_f16c()) {
    return f16_bytes_to_bf16_avx2(src_f16_le, n, dst);
  }
#endif
  for (size_t i = 0u; i < n; ++i) {
    float f = 0.0f;
    if (!f16_to_f32_finite(read_u16_le(src_f16_le + i * 2u), f)) return false;
    if (!f32_to_bf16_finite(f, dst[i])) return false;
  }
  return true;
}

inline bool f16_bytes_to_f32_into(const uint8_t *src_f16_le, size_t n, float *dst) noexcept {
  if (n == 0u) return true;
#if INFERD_MK_X86_SIMD
  if (n >= 16u && detail::cpu_has_avx2_f16c()) {
    return f16_bytes_to_f32_avx2(src_f16_le, n, dst);
  }
#endif
  for (size_t i = 0u; i < n; ++i) {
    if (!f16_to_f32_finite(read_u16_le(src_f16_le + i * 2u), dst[i])) return false;
  }
  return true;
}

// Fast zero-allocation MKKV wire validation (finiteness + canonical int8_g32 checks).
inline int mkkv_validate_tensor_wire(const uint8_t *data, size_t data_len,
                                     const uint8_t *scales_f16, size_t scales_len,
                                     int quant, size_t n_elements) noexcept {
  if (quant == kMkkvQuantBf16) {
    if (n_elements > (static_cast<size_t>(-1) / 2u) || data_len != n_elements * 2u || scales_len != 0u) {
      return kWireBadHeader;
    }
    for (size_t i = 0u; i < n_elements; ++i) {
      if ((read_u16_le(data + i * 2u) & 0x7F80u) == 0x7F80u) return kWireNonFinite;
    }
    return kWireOk;
  }
  if ((n_elements % 32u) != 0u) return kWireBadHeader;
  const size_t n_groups = n_elements / 32u;
  if (scales_len != n_groups * 2u) return kWireBadHeader;

  if (quant == kMkkvQuantInt8G32) {
    if (data_len != n_elements) return kWireBadHeader;
    for (size_t g = 0u; g < n_groups; ++g) {
      const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
      if ((s_bits & 0x7C00u) == 0x7C00u) return kWireNonFinite;
      if ((s_bits & 0x8000u) != 0u) return kWireBadQuant;
      const uint8_t *grp = data + g * 32u;
      if (s_bits == 0u) {
        for (size_t j = 0u; j < 32u; ++j) {
          if (grp[j] != 0u) return kWireBadQuant;
        }
      } else {
        for (size_t j = 0u; j < 32u; ++j) {
          if (grp[j] == 0x80u) return kWireBadQuant;
        }
      }
    }
    return kWireOk;
  }

  if (quant == kMkkvQuantInt4G32) {
    if (data_len != n_elements / 2u) return kWireBadHeader;
    for (size_t g = 0u; g < n_groups; ++g) {
      const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
      if ((s_bits & 0x7C00u) == 0x7C00u) return kWireNonFinite;
    }
    return kWireOk;
  }
  return kWireBadQuant;
}

// Direct MKKV wire -> BF16 decode for elements [elem_off, elem_off + count).
// Eliminates full-layer FP32 staging buffers while matching mk_mkkv_dequantize_tensor + mk_f32_to_bf16_finite bit-for-bit.
inline int mkkv_dequant_range_to_bf16(const uint8_t *data, size_t data_len,
                                      const uint8_t *scales_f16, size_t scales_len,
                                      int quant, size_t total_elems,
                                      size_t elem_off, size_t count,
                                      uint16_t *dst_bf16) noexcept {
  if (count == 0u) return kWireOk;
  if (elem_off > total_elems || count > total_elems - elem_off) return kWireBadHeader;

  if (quant == kMkkvQuantBf16) {
    if (data_len != total_elems * 2u || scales_len != 0u) return kWireBadHeader;
    const uint8_t *src = data + elem_off * 2u;
    for (size_t i = 0u; i < count; ++i) {
      const uint16_t bits = read_u16_le(src + i * 2u);
      if ((bits & 0x7F80u) == 0x7F80u) return kWireNonFinite;
      dst_bf16[i] = bits;
    }
    return kWireOk;
  }

  if ((total_elems % 32u) != 0u) return kWireBadHeader;
  const size_t total_groups = total_elems / 32u;
  if (scales_len != total_groups * 2u) return kWireBadHeader;

  if (quant == kMkkvQuantInt8G32) {
    if (data_len != total_elems) return kWireBadHeader;
    size_t done = 0u;
    while (done < count) {
      const size_t pos = elem_off + done;
      const size_t g = pos / 32u;
      const size_t in_g = pos % 32u;
      const size_t take = std::min(count - done, 32u - in_g);
      const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
      if ((s_bits & 0x7C00u) == 0x7C00u) return kWireNonFinite;
      if ((s_bits & 0x8000u) != 0u) return kWireBadQuant;
      float scale = 0.0f;
      if (!f16_to_f32_finite(s_bits, scale)) return kWireNonFinite;
      const uint8_t *grp = data + g * 32u + in_g;
      uint16_t *out = dst_bf16 + done;
      if (s_bits == 0u) {
        for (size_t j = 0u; j < take; ++j) {
          if (grp[j] != 0u) return kWireBadQuant;
        }
        std::memset(out, 0, take * sizeof(uint16_t));
      } else {
        for (size_t j = 0u; j < take; ++j) {
          const int8_t q = u8_to_i8(grp[j]);
          if (q == -128) return kWireBadQuant;
          if (!f32_to_bf16_finite(static_cast<float>(q) * scale, out[j])) return kWireNonFinite;
        }
      }
      done += take;
    }
    return kWireOk;
  }

  if (quant == kMkkvQuantInt4G32) {
    if (data_len != total_elems / 2u) return kWireBadHeader;
    size_t done = 0u;
    while (done < count) {
      const size_t pos = elem_off + done;
      const size_t g = pos / 32u;
      const size_t in_g = pos % 32u;
      const size_t take = std::min(count - done, 32u - in_g);
      float scale = 0.0f;
      if (!f16_to_f32_finite(read_u16_le(scales_f16 + g * 2u), scale)) return kWireNonFinite;
      const uint8_t *grp = data + g * 16u;
      uint16_t *out = dst_bf16 + done;
      if (in_g == 0u && take == 32u) {
        for (size_t b = 0u; b < 16u; ++b) {
          const uint8_t packed = grp[b];
          const int lo = static_cast<int>(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
          const int hi = static_cast<int>(packed >> 4u) - (((packed & 0x80u) != 0u) ? 16 : 0);
          if (!f32_to_bf16_finite(static_cast<float>(lo) * scale, out[b * 2u]) ||
              !f32_to_bf16_finite(static_cast<float>(hi) * scale, out[b * 2u + 1u])) {
            return kWireNonFinite;
          }
        }
      } else {
        for (size_t j = 0u; j < take; ++j) {
          const size_t idx = in_g + j;
          const uint8_t packed = grp[idx >> 1u];
          const int q = ((idx & 1u) == 0u)
                            ? (static_cast<int>(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0))
                            : (static_cast<int>(packed >> 4u) - (((packed & 0x80u) != 0u) ? 16 : 0));
          if (!f32_to_bf16_finite(static_cast<float>(q) * scale, out[j])) return kWireNonFinite;
        }
      }
      done += take;
    }
    return kWireOk;
  }
  return kWireBadQuant;
}

// Direct MKKV wire -> FP32 decode for a single row/range [elem_off, elem_off + count) into an L1-resident buffer.
inline int mkkv_dequant_range_to_f32(const uint8_t *data, size_t data_len,
                                     const uint8_t *scales_f16, size_t scales_len,
                                     int quant, size_t total_elems,
                                     size_t elem_off, size_t count,
                                     float *dst_f32) noexcept {
  if (count == 0u) return kWireOk;
  if (elem_off > total_elems || count > total_elems - elem_off) return kWireBadHeader;

  if (quant == kMkkvQuantBf16) {
    if (data_len != total_elems * 2u || scales_len != 0u) return kWireBadHeader;
    const uint8_t *src = data + elem_off * 2u;
    for (size_t i = 0u; i < count; ++i) {
      if (!bf16_to_f32_finite(read_u16_le(src + i * 2u), dst_f32[i])) return kWireNonFinite;
    }
    return kWireOk;
  }

  if ((total_elems % 32u) != 0u) return kWireBadHeader;
  const size_t total_groups = total_elems / 32u;
  if (scales_len != total_groups * 2u) return kWireBadHeader;

  if (quant == kMkkvQuantInt8G32) {
    if (data_len != total_elems) return kWireBadHeader;
    size_t done = 0u;
    while (done < count) {
      const size_t pos = elem_off + done;
      const size_t g = pos / 32u;
      const size_t in_g = pos % 32u;
      const size_t take = std::min(count - done, 32u - in_g);
      const uint16_t s_bits = read_u16_le(scales_f16 + g * 2u);
      if ((s_bits & 0x7C00u) == 0x7C00u) return kWireNonFinite;
      if ((s_bits & 0x8000u) != 0u) return kWireBadQuant;
      float scale = 0.0f;
      if (!f16_to_f32_finite(s_bits, scale)) return kWireNonFinite;
      const uint8_t *grp = data + g * 32u + in_g;
      float *out = dst_f32 + done;
      if (s_bits == 0u) {
        for (size_t j = 0u; j < take; ++j) {
          if (grp[j] != 0u) return kWireBadQuant;
        }
        std::memset(out, 0, take * sizeof(float));
      } else {
        for (size_t j = 0u; j < take; ++j) {
          const int8_t q = u8_to_i8(grp[j]);
          if (q == -128) return kWireBadQuant;
          const float v = static_cast<float>(q) * scale;
          if (!std::isfinite(v)) return kWireNonFinite;
          out[j] = v;
        }
      }
      done += take;
    }
    return kWireOk;
  }

  if (quant == kMkkvQuantInt4G32) {
    if (data_len != total_elems / 2u) return kWireBadHeader;
    size_t done = 0u;
    while (done < count) {
      const size_t pos = elem_off + done;
      const size_t g = pos / 32u;
      const size_t in_g = pos % 32u;
      const size_t take = std::min(count - done, 32u - in_g);
      float scale = 0.0f;
      if (!f16_to_f32_finite(read_u16_le(scales_f16 + g * 2u), scale)) return kWireNonFinite;
      const uint8_t *grp = data + g * 16u;
      float *out = dst_f32 + done;
      if (in_g == 0u && take == 32u) {
        for (size_t b = 0u; b < 16u; ++b) {
          const uint8_t packed = grp[b];
          const int lo = static_cast<int>(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
          const int hi = static_cast<int>(packed >> 4u) - (((packed & 0x80u) != 0u) ? 16 : 0);
          const float v0 = static_cast<float>(lo) * scale;
          const float v1 = static_cast<float>(hi) * scale;
          if (!std::isfinite(v0) || !std::isfinite(v1)) return kWireNonFinite;
          out[b * 2u] = v0;
          out[b * 2u + 1u] = v1;
        }
      } else {
        for (size_t j = 0u; j < take; ++j) {
          const size_t idx = in_g + j;
          const uint8_t packed = grp[idx >> 1u];
          const int q = ((idx & 1u) == 0u)
                            ? (static_cast<int>(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0))
                            : (static_cast<int>(packed >> 4u) - (((packed & 0x80u) != 0u) ? 16 : 0));
          const float v = static_cast<float>(q) * scale;
          if (!std::isfinite(v)) return kWireNonFinite;
          out[j] = v;
        }
      }
      done += take;
    }
    return kWireOk;
  }
  return kWireBadQuant;
}

// Direct MHSP / CHSP wire (F16 or Q8_0) -> BF16 decode for elements [elem_off, elem_off + count).
inline int hybrid_kv_dequant_range_to_bf16(const uint8_t *data, size_t data_len, uint8_t kv_type,
                                           size_t total_elems, size_t elem_off, size_t count,
                                           uint16_t *dst_bf16) noexcept {
  if (count == 0u) return kWireOk;
  if (elem_off > total_elems || count > total_elems - elem_off) return kWireBadHeader;

  if (kv_type == kHybridKvF16) {
    if (data_len != total_elems * 2u) return kWireBadHeader;
    return f16_bytes_to_bf16_into(data + elem_off * 2u, count, dst_bf16) ? kWireOk : kWireNonFinite;
  }

  if (kv_type == kHybridKvQ8_0) {
    if ((total_elems % 32u) != 0u || data_len != (total_elems / 32u) * 34u) return kWireBadHeader;
    size_t done = 0u;
    while (done < count) {
      const size_t pos = elem_off + done;
      const size_t blk = pos / 32u;
      const size_t in_blk = pos % 32u;
      const size_t take = std::min(count - done, 32u - in_blk);
      const uint8_t *bp = data + blk * 34u;
      float scale = 0.0f;
      if (!f16_to_f32_finite(read_u16_le(bp), scale)) return kWireNonFinite;
      const uint8_t *qs = bp + 2u + in_blk;
      uint16_t *out = dst_bf16 + done;
      for (size_t j = 0u; j < take; ++j) {
        const float v = static_cast<float>(u8_to_i8(qs[j])) * scale;
        if (!f32_to_bf16_finite(v, out[j])) return kWireNonFinite;
      }
      done += take;
    }
    return kWireOk;
  }
  return kWireBadQuant;
}

// Direct MHSP / CHSP wire (F16 or Q8_0) -> FP32 decode for elements [elem_off, elem_off + count).
inline int hybrid_kv_dequant_range_to_f32(const uint8_t *data, size_t data_len, uint8_t kv_type,
                                          size_t total_elems, size_t elem_off, size_t count,
                                          float *dst_f32) noexcept {
  if (count == 0u) return kWireOk;
  if (elem_off > total_elems || count > total_elems - elem_off) return kWireBadHeader;

  if (kv_type == kHybridKvF16) {
    if (data_len != total_elems * 2u) return kWireBadHeader;
    return f16_bytes_to_f32_into(data + elem_off * 2u, count, dst_f32) ? kWireOk : kWireNonFinite;
  }

  if (kv_type == kHybridKvQ8_0) {
    if ((total_elems % 32u) != 0u || data_len != (total_elems / 32u) * 34u) return kWireBadHeader;
    size_t done = 0u;
    while (done < count) {
      const size_t pos = elem_off + done;
      const size_t blk = pos / 32u;
      const size_t in_blk = pos % 32u;
      const size_t take = std::min(count - done, 32u - in_blk);
      const uint8_t *bp = data + blk * 34u;
      float scale = 0.0f;
      if (!f16_to_f32_finite(read_u16_le(bp), scale)) return kWireNonFinite;
      const uint8_t *qs = bp + 2u + in_blk;
      float *out = dst_f32 + done;
      for (size_t j = 0u; j < take; ++j) {
        const float v = static_cast<float>(u8_to_i8(qs[j])) * scale;
        if (!std::isfinite(v)) return kWireNonFinite;
        out[j] = v;
      }
      done += take;
    }
    return kWireOk;
  }
  return kWireBadQuant;
}

// Single-row KV8 (I8 + per-row scale) packer matching inferd's pack_kv8_row bit-for-bit.
inline bool pack_kv8_row_checked(const float *src, size_t hd, int8_t *dst, float &out_scale) noexcept {
  float amax = 0.0f;
  for (size_t d = 0u; d < hd; ++d) {
    const float v = src[d];
    if (!std::isfinite(v)) return false;
    const float av = std::fabs(v);
    if (av > amax) amax = av;
  }
  const float scale = amax > 0.0f ? (amax / 127.0f) : 0.0f;
  out_scale = scale;
  if (scale == 0.0f) {
    std::memset(dst, 0, hd);
    return true;
  }
  const float inv = 127.0f / amax;
  for (size_t d = 0u; d < hd; ++d) {
    const long q = std::lround(src[d] * inv);
    dst[d] = static_cast<int8_t>(std::clamp<long>(q, -127L, 127L));
  }
  return true;
}

// Cache-blocked 16x16 GDN state transpose: canonical [NV, DV, DK] -> CUDA FN [NV, DK, DV] with inline finiteness check.
inline bool transpose_gdn_nv_dv_dk_to_nv_dk_dv(const float *src, float *dst,
                                              size_t nv, size_t dv, size_t dk) noexcept {
  constexpr size_t kTile = 16u;
  for (size_t hi = 0u; hi < nv; ++hi) {
    const float *sp = src + hi * dv * dk;
    float *dp = dst + hi * dk * dv;
    for (size_t v0 = 0u; v0 < dv; v0 += kTile) {
      const size_t v_end = std::min(v0 + kTile, dv);
      for (size_t k0 = 0u; k0 < dk; k0 += kTile) {
        const size_t k_end = std::min(k0 + kTile, dk);
        for (size_t vi = v0; vi < v_end; ++vi) {
          const float *srow = sp + vi * dk;
          for (size_t ki = k0; ki < k_end; ++ki) {
            const float val = srow[ki];
            if (!std::isfinite(val)) return false;
            dp[ki * dv + vi] = val;
          }
        }
      }
    }
  }
  return true;
}

// Groups consecutive physical page IDs `pages[i + k] == pages[i] + k` into contiguous transfer runs.
// Calls `fn(size_t logical_start, size_t phys_start, size_t run_len) -> bool`; stops early if `fn` returns false.
template <typename Fn>
inline bool coalesce_contiguous_page_runs(const std::vector<int> &pages, size_t need_pages, Fn &&fn) {
  size_t pi = 0u;
  while (pi < need_pages) {
    const int p0 = pages[pi];
    size_t run = 1u;
    while (pi + run < need_pages && pages[pi + run] == p0 + static_cast<int>(run)) {
      ++run;
    }
    if (!fn(pi, static_cast<size_t>(p0), run)) return false;
    pi += run;
  }
  return true;
}

} // namespace inferd::mk_accel

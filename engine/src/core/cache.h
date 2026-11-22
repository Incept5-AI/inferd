// The cache and state taxonomy (refactor P9; 01-model-runtime.md §2.2-2.3, PLAN.md §2): what a model keeps between
// steps, described as data so the runtime (scheduler, spill tier, snapshots) can size, copy and serialize it without
// knowing the model. Plain C++: no Metal or backend headers. The buffers live in the backend's CacheStore
// (src/cache_store.h).
//
// Paged caches share one block-id space: every paged spec holds rows_per_block rows of every KV block, so a block is
// the unit of admission, the prefix trie and spill. Paged storage is in head planes, [planes][n_blocks *
// rows_per_block][row], with an optional float scale per (plane, row) in a separate buffer ([planes][slots]).
// Slot caches are per-sequence state that cannot be rebuilt from the paged caches (snapshotted by copy).
#pragma once
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>
#include "consts.h"

namespace core {

enum class CacheKind : uint8_t {
  PagedKV,      // attention K or V, head planes [Hkv][slots][Dh]
  PagedLatent,  // one latent plane [slots][Dl] (MLA)
  PagedIndex,   // indexer keys [slots][Di] (DSA), or opaque index planes (Flash-Next QSA keys)
  PagedPooled,  // rows_per_block = KV_BLOCK / ratio
  PagedWindow,  // paged like PagedKV; attention reads only the last `window` positions
  SlotRecurrent,  // recurrent state (GDN conv tail / matrix state)
  SlotRing,     // a per-slot ring of window + kMaxBlock rows
  SlotFixed,    // small opaque per-slot state (Flash-Next PLE history)
};
inline bool is_paged(CacheKind k) { return k <= CacheKind::PagedWindow; }

// Element storage of a cache. Bound to options: KV8 -> I8 (+ scales), KV4 -> I4 (+ scales), STATE_BF16 -> BF16.
enum class Precision : uint8_t { BF16, I8, I4, F32 };
inline int bits(Precision p) { return p == Precision::I8 ? 8 : p == Precision::I4 ? 4 : p == Precision::F32 ? 32 : 16; }

// How a cache returns to the committed position after a rejected speculative verify.
enum class RollbackMode : uint8_t {
  None,          // paged: rows past the commit are simply overwritten
  Replay,        // per-step tapes, replayed over the accepted rows (GDN today, PLE)
  DeferredFold,  // the accepted prefix is folded in at the next step (Spark); not used on Metal yet
  Ring,          // ring indexed by position: rejected rows are rewritten
};

struct CacheSpec {
  CacheKind kind = CacheKind::PagedKV;
  int layer = -1;     // model layer, or -1 (MTP head, QSA planes)
  int pass = 0;       // loop pass of a layer that runs more than once per token with its own cache (Inkling: layers
                      // 6..17 run 3 passes, 48 cache layers from 24; I1). 0 = single-pass models (unchanged hashes)
  std::string name;   // "L3.k", "gdn7.ssm", "mtp.v", "qsa0.k" (debug, describe())
  // Paged kinds. pool / side: the model's KV pool (its kernels bind kc/vc/ks/vs[pool]) and side (0: K -> kc/ks,
  // 1: V -> vc/vs). A pool without a side-1 spec, or a spec without scales, binds a 16-byte placeholder.
  int pool = -1, side = 0;
  int rows_per_block = KV_BLOCK, planes = 1, row_elems = 0;
  Precision prec = Precision::BF16;
  bool scales = false;  // a float per (plane, row)
  int window = 0;       // PagedWindow / SlotRing
  // Slot kinds: bytes per slot.
  size_t per_slot = 0;
  RollbackMode rollback = RollbackMode::None;

  bool paged() const { return is_paged(kind); }
  size_t row_bytes() const { return (size_t)row_elems * bits(prec) / 8; }   // one row of one plane
  size_t plane_block_bytes() const { return (size_t)rows_per_block * row_bytes(); }
  size_t plane_block_scale_bytes() const { return scales ? (size_t)rows_per_block * 4 : 0; }
  size_t block_bytes() const { return paged() ? (size_t)planes * (plane_block_bytes() + plane_block_scale_bytes()) : 0; }
  size_t slot_bytes() const { return paged() ? 0 : per_slot; }
};

struct CacheLayout {
  std::vector<CacheSpec> specs;  // paged specs pool by pool (side 0 then 1), then slot specs in allocation order
  int page_tokens = KV_BLOCK;

  size_t block_bytes() const { size_t b = 0; for (auto& s : specs) b += s.block_bytes(); return b; }
  size_t slot_bytes() const { size_t b = 0; for (auto& s : specs) b += s.slot_bytes(); return b; }
  bool stateless() const { for (auto& s : specs) if (!s.paged()) return false; return true; }
  int pools() const { int n = 0; for (auto& s : specs) if (s.paged() && s.pool + 1 > n) n = s.pool + 1; return n; }
  // The spec of (pool, side), or -1.
  int find(int pool, int side) const {
    for (size_t i = 0; i < specs.size(); i++)
      if (specs[i].paged() && specs[i].pool == pool && specs[i].side == side) return (int)i;
    return -1;
  }
  // Uniform: every paged spec has the same planes, row width, precision and scales (what spill.h assumed before P9).
  bool uniform() const {
    const CacheSpec* f = nullptr;
    for (auto& s : specs) {
      if (!s.paged()) continue;
      if (!f) { f = &s; continue; }
      if (s.planes != f->planes || s.row_elems != f->row_elems || s.prec != f->prec || s.scales != f->scales ||
          s.rows_per_block != f->rows_per_block)
        return false;
    }
    return true;
  }
  // The regions of block b, in the spill file's order: pool by pool, plane by plane: K rows, V rows, K scales,
  // V scales (for a uniform Qwen layout exactly spill.h's pre-P9 order, so existing SSD caches still load). ns: rows
  // per plane (n_blocks * KV_BLOCK). f(spec, scale, byte offset into the spec's data or scale buffer, bytes).
  template <class F> void walk_block(int b, size_t ns, F&& f) const {
    const int P = pools();
    for (int p = 0; p < P; p++) {
      const int si[2] = {find(p, 0), find(p, 1)};
      int planes = 0;
      for (int s : si) if (s >= 0 && specs[s].planes > planes) planes = specs[s].planes;
      for (int h = 0; h < planes; h++) {
        for (int pass = 0; pass < 2; pass++)
          for (int s : si) {
            if (s < 0 || h >= specs[s].planes || (pass && !specs[s].scales)) continue;
            const CacheSpec& c = specs[s];
            const size_t row = (size_t)h * ns + (size_t)b * c.rows_per_block;
            if (pass) f(s, true, row * 4, c.plane_block_scale_bytes());
            else f(s, false, row * c.row_bytes(), c.plane_block_bytes());
          }
      }
    }
  }
  // The regions of slot s: every slot spec in layout order. f(spec, byte offset, bytes).
  template <class F> void walk_slot(int s, F&& f) const {
    for (size_t i = 0; i < specs.size(); i++)
      if (!specs[i].paged()) f((int)i, (size_t)s * specs[i].per_slot, specs[i].per_slot);
  }
  bool multipass() const { for (auto& s : specs) if (s.pass) return true; return false; }
  // FNV-1a over every spec's geometry (kind, layer, pass, pool, side, planes, rows, row width, precision, scales, window,
  // per-slot bytes, rollback): the spill manifest adds it for layouts whose totals alone cannot tell them apart
  // (multi-pass), so a cache from another layout never loads.
  uint64_t geometry_hash() const {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t v) { for (int i = 0; i < 8; i++) { h ^= (v >> (8 * i)) & 255; h *= 1099511628211ull; } };
    for (auto& s : specs) {
      mix((uint64_t)s.kind); mix((uint64_t)(int64_t)s.layer); mix((uint64_t)s.pass); mix((uint64_t)(int64_t)s.pool);
      mix((uint64_t)s.side); mix((uint64_t)s.planes); mix((uint64_t)s.rows_per_block); mix((uint64_t)s.row_elems);
      mix((uint64_t)s.prec); mix((uint64_t)s.scales); mix((uint64_t)s.window); mix((uint64_t)s.per_slot);
      mix((uint64_t)s.rollback);
    }
    return h;
  }
  // One line per spec (INFERD_DEBUG, spill geometry for non-Qwen layouts later).
  std::string describe() const {
    static const char* kn[] = {"PagedKV", "PagedLatent", "PagedIndex", "PagedPooled", "PagedWindow", "SlotRecurrent",
                               "SlotRing", "SlotFixed"};
    static const char* pn[] = {"bf16", "i8", "i4", "f32"};
    std::string o;
    char b[200];
    for (auto& s : specs) {
      if (s.pass) { snprintf(b, sizeof b, "[pass %d] ", s.pass); o += b; }
      if (s.paged())
        snprintf(b, sizeof b, "%s %s pool %d side %d planes %d x %d rows x %d %s%s%s\n", s.name.c_str(), kn[(int)s.kind],
                 s.pool, s.side, s.planes, s.rows_per_block, s.row_elems, pn[(int)s.prec], s.scales ? " +scales" : "",
                 s.window ? (" window " + std::to_string(s.window)).c_str() : "");
      else
        snprintf(b, sizeof b, "%s %s %zu B/slot%s%s\n", s.name.c_str(), kn[(int)s.kind], s.per_slot,
                 s.rollback == RollbackMode::Replay ? " replay" : s.rollback == RollbackMode::Ring ? " ring" : "",
                 s.window ? (" window " + std::to_string(s.window)).c_str() : "");
      o += b;
    }
    return o;
  }
};

}  // namespace core

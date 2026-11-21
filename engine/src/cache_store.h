// The Metal backend's cache buffers (refactor P9; 01-model-runtime.md §2.3): one buffer (plus a scale buffer) per
// paged spec of a core::CacheLayout and one per slot spec, with generic snapshot copies, zeroing and the region walk
// the spill tier serializes. A model resolves its kernels' bindings (kc / vc / ks / vs per pool, its slot-state
// buffers) from here once after each allocation.
#pragma once
#include <algorithm>
#include <cstring>
#include <vector>
#include "core/cache.h"
#include "backend/metal/gpu.h"

struct CacheStore {
  core::CacheLayout L;
  int n_blocks = 0, n_slots = 0;
  std::vector<BufRef> data, scales;  // per spec (scales: paged specs with scales only)
  // Per pool: the bindings the kernels use. A missing side or scale buffer is a 16-byte placeholder (bindable,
  // never read).
  std::vector<BufRef> kc, vc, ks, vs;

  void set_layout(const core::CacheLayout& l) {
    L = l;
    data.assign(L.specs.size(), BufRef());
    scales.assign(L.specs.size(), BufRef());
  }
  size_t ns() const { return (size_t)n_blocks * KV_BLOCK; }  // rows per plane (every paged spec: KV_BLOCK rows a block)

  // (Re)allocate every paged spec for nb blocks. Pool by pool: K data, V data, K scales, V scales (the order and sizes
  // Qwen35::alloc_kv used before P9).
  void alloc_blocks(Gpu& g, int nb) {
    n_blocks = nb;
    kc.clear(); vc.clear(); ks.clear(); vs.clear();
    const int P = L.pools();
    for (int p = 0; p < P; p++) {
      const int si[2] = {L.find(p, 0), L.find(p, 1)};
      BufRef d[2], sc[2];
      for (int s = 0; s < 2; s++) {
        if (si[s] < 0) { d[s] = BufRef(g.alloc(16)); continue; }
        const core::CacheSpec& c = L.specs[si[s]];
        if (c.rows_per_block != KV_BLOCK) { fprintf(stderr, "CacheStore: rows_per_block %d unsupported\n", c.rows_per_block); abort(); }
        data[si[s]] = d[s] = BufRef(g.alloc((size_t)c.planes * ns() * c.row_bytes()));
      }
      for (int s = 0; s < 2; s++) {
        if (si[s] >= 0 && L.specs[si[s]].scales) scales[si[s]] = sc[s] = BufRef(g.alloc((size_t)L.specs[si[s]].planes * ns() * 4));
        else sc[s] = BufRef(g.alloc(16));
      }
      kc.push_back(d[0]), vc.push_back(d[1]), ks.push_back(sc[0]), vs.push_back(sc[1]);
    }
  }
  // Allocate slot spec i for n slots (the model calls this where it allocated that state before P9).
  BufRef alloc_slot(Gpu& g, int i, int n) {
    n_slots = n;
    return data[i] = BufRef(g.alloc((size_t)n * L.specs[i].per_slot));
  }
  int slot_spec(const char* name) const {
    for (size_t i = 0; i < L.specs.size(); i++) if (L.specs[i].name == name) return (int)i;
    return -1;
  }

  // The regions of block b (every paged spec, head-plane aware) and of slot s, in the spill file's order
  // (core::CacheLayout::walk_block / walk_slot). f(ptr, bytes).
  template <class F> void block_regions(int b, F&& f) const {
    L.walk_block(b, ns(), [&](int s, bool sc, size_t off, size_t n) { f((sc ? scales : data)[s].ptr<char>() + off, n); });
  }
  template <class F> void slot_regions(int s, F&& f) const {
    L.walk_slot(s, [&](int i, size_t off, size_t n) { if (data[i].buf) f(data[i].ptr<char>() + off, n); });
  }
  // Snapshot / restore and reset of slot state (every slot spec, in layout order).
  void encode_copy_slot(id<MTLBlitCommandEncoder> b, int src, int dst) const {
    for (size_t i = 0; i < L.specs.size(); i++) {
      const core::CacheSpec& c = L.specs[i];
      if (c.paged() || !data[i].buf) continue;
      const size_t ps = c.per_slot;
      [b copyFromBuffer:data[i].buf sourceOffset:src * ps toBuffer:data[i].buf destinationOffset:dst * ps size:ps];
    }
  }
  void encode_zero_slot(id<MTLBlitCommandEncoder> b, int s) const {
    for (size_t i = 0; i < L.specs.size(); i++) {
      const core::CacheSpec& c = L.specs[i];
      if (c.paged() || !data[i].buf) continue;
      [b fillBuffer:data[i].buf range:NSMakeRange(s * c.per_slot, c.per_slot) value:0];
    }
  }
  // A copy of paged block src into block dst (every paged spec and its scales, head-plane aware): a snapshot that does
  // not end on a block keeps a private copy of its partial last block (refactor P15, 01 §7.3 copy_page).
  void encode_copy_page(id<MTLBlitCommandEncoder> b, int src, int dst) const {
    struct R { int s; bool sc; size_t off, n; };
    std::vector<R> rs, rd;
    L.walk_block(src, ns(), [&](int s, bool sc, size_t off, size_t n) { rs.push_back({s, sc, off, n}); });
    L.walk_block(dst, ns(), [&](int s, bool sc, size_t off, size_t n) { rd.push_back({s, sc, off, n}); });
    for (size_t i = 0; i < rs.size() && i < rd.size(); i++) {
      const BufRef& r = (rs[i].sc ? scales : data)[rs[i].s];
      [b copyFromBuffer:r.buf sourceOffset:r.off + rs[i].off toBuffer:r.buf destinationOffset:r.off + rd[i].off size:rs[i].n];
    }
  }
  void zero_slot(int s) {
    for (size_t i = 0; i < L.specs.size(); i++) {
      const core::CacheSpec& c = L.specs[i];
      if (c.paged() || !data[i].buf) continue;
      memset(data[i].ptr<char>() + (size_t)s * c.per_slot, 0, c.per_slot);
    }
  }
};

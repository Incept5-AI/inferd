// The Metal backend's cache buffers (refactor P9; 01-model-runtime.md §2.3): one buffer (plus a scale buffer) per
// paged spec of a core::CacheLayout and one per slot spec, with generic snapshot copies, zeroing and the region walk
// the spill tier serializes. A model resolves its kernels' bindings (kc / vc / ks / vs per pool, its slot-state
// buffers) from here once after each allocation.
#pragma once
#include <algorithm>
#include <cstring>
#include <string>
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
  // ---- Elastic KV (ELASTIC_KV, issue #24) ----
  // The paged buffers as Metal 4 placement sparse buffers over a fixed virtual space of nb blocks (head planes indexed
  // exactly as a dense nb-block pool: same ns, same offsets, so kernels and bits are unchanged), with the physical pages
  // of each extent (E blocks, every paged spec and its scales) in one placement heap of their own, mapped in and out
  // by extent(). The heaps are shared-storage, and a shared placement buffer over each heap ("view") gives the host the
  // block regions the SSD tier reads and writes (the sparse buffers themselves must be private: no contents pointer).
  // Fresh heaps read zero (a fresh shared allocation). Probed on M6 and M5 Ultra (macOS 27.2): unbacked reads return 0,
  // and mapped pages read back exactly through both the sparse buffer and the view.
  bool sparse = false;
  int ext_blocks = 0;
  size_t page = 0, page_sc = 0, heap_bytes = 0;
  MTLSparsePageSize page_enum = MTLSparsePageSize64, page_sc_enum = MTLSparsePageSize64;
  id<MTL4CommandQueue> q4 = nil;
  id<MTLSharedEvent> ev = nil;
  uint64_t evv = 0;
  id<MTLResidencySet> rset = nil;
  bool own_rset = false;
  std::vector<std::vector<size_t>> rofs;  // [spec][plane * 2 + scale]: the range's offset in an extent's heap
  std::vector<id<MTLHeap>> heaps;         // per extent (nil: not committed)
  std::vector<id<MTLBuffer>> views;       // per extent: the host's view of its heap
  static MTLSparsePageSize page_of(size_t b) {
    return b >= 262144 ? MTLSparsePageSize256 : b >= 65536 ? MTLSparsePageSize64 : MTLSparsePageSize16;
  }
  std::string alloc_blocks_sparse(Gpu& g, int nb, int E, int page_kb) {
    if (![g.dev respondsToSelector:@selector(supportsPlacementSparse)] || !g.dev.supportsPlacementSparse)
      return "this GPU / macOS has no placement sparse buffers (macOS 26.4+)";
    if (page_kb != 16 && page_kb != 64 && page_kb != 256) return "ELASTIC_PAGE_KB must be 16, 64 or 256";
    if (nb % E) return "the block space is not a multiple of the extent";
    sparse = true;
    ext_blocks = E;
    n_blocks = nb;
    page = (size_t)page_kb << 10;
    page_sc = std::min<size_t>(page, 65536);
    page_enum = page_of(page), page_sc_enum = page_of(page_sc);
    kc.clear(); vc.clear(); ks.clear(); vs.clear();
    rofs.assign(L.specs.size(), {});
    heap_bytes = 0;
    const size_t erows = (size_t)E * KV_BLOCK;
    // heap layout: every data range first (multiples of page), then the scale ranges (multiples of page_sc)
    for (int pass = 0; pass < 2; pass++)
      for (size_t i = 0; i < L.specs.size(); i++) {
        const core::CacheSpec& c = L.specs[i];
        if (!c.paged() || (pass && !c.scales)) continue;
        if (c.rows_per_block != KV_BLOCK) return "rows_per_block " + std::to_string(c.rows_per_block) + " unsupported";
        rofs[i].resize((size_t)c.planes * 2, 0);
        const size_t bytes = erows * (pass ? 4 : c.row_bytes()), pg = pass ? page_sc : page;
        if (bytes % pg) return "an extent's range of " + c.name + " (" + std::to_string(bytes) + " B) is not a multiple of the " +
                               std::to_string(pg >> 10) + " KiB page (raise ELASTIC_EXTENT or lower ELASTIC_PAGE_KB)";
        for (int h = 0; h < c.planes; h++) {
          heap_bytes = (heap_bytes + pg - 1) / pg * pg;
          rofs[i][(size_t)h * 2 + pass] = heap_bytes;
          heap_bytes += bytes;
        }
      }
    heap_bytes = (heap_bytes + page - 1) / page * page;
    const int P = L.pools();
    for (int p = 0; p < P; p++) {
      const int si[2] = {L.find(p, 0), L.find(p, 1)};
      BufRef d[2], sc[2];
      for (int s = 0; s < 2; s++) {
        if (si[s] < 0) { d[s] = BufRef(g.alloc(16)); continue; }
        const core::CacheSpec& c = L.specs[si[s]];
        id<MTLBuffer> b = [g.dev newBufferWithLength:(size_t)c.planes * ns() * c.row_bytes() options:MTLResourceStorageModePrivate
                             placementSparsePageSize:page_enum];
        if (!b) return "no " + std::to_string((size_t)c.planes * ns() * c.row_bytes() >> 20) + " MiB virtual buffer for " + c.name +
                       " (lower KV_MAX_GIB)";
        data[si[s]] = d[s] = BufRef(b);
      }
      for (int s = 0; s < 2; s++) {
        if (si[s] >= 0 && L.specs[si[s]].scales) {
          id<MTLBuffer> b = [g.dev newBufferWithLength:(size_t)L.specs[si[s]].planes * ns() * 4 options:MTLResourceStorageModePrivate
                               placementSparsePageSize:page_sc_enum];
          if (!b) return "no virtual scale buffer for " + L.specs[si[s]].name;
          scales[si[s]] = sc[s] = BufRef(b);
        } else {
          sc[s] = BufRef(g.alloc(16));
        }
      }
      kc.push_back(d[0]), vc.push_back(d[1]), ks.push_back(sc[0]), vs.push_back(sc[1]);
    }
    q4 = [g.dev newMTL4CommandQueue];
    ev = [g.dev newSharedEvent];
    if (g.resident) rset = g.resident;
    else {
      NSError* err = nil;
      MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
      rset = [g.dev newResidencySetWithDescriptor:d error:&err];
      if (!rset) return "no residency set for the extent heaps";
      [rset requestResidency];
      [g.queue addResidencySet:rset];
      own_rset = true;
    }
    heaps.assign(nb / E, nil);
    views.assign(nb / E, nil);
    return "";
  }
  // Map (on) or unmap extent e in every paged buffer; synchronous (returns once the mapping is in place). Unmap only
  // with nothing in flight that reads or writes the extent (the scheduler drains first; its blocks are free).
  bool extent(Gpu& g, int e, bool on) {
    if (!sparse || e < 0 || e >= (int)heaps.size() || (on == (heaps[e] != nil))) return false;
    id<MTLHeap> heap = nil;
    if (on) {
      MTLHeapDescriptor* hd = [MTLHeapDescriptor new];
      hd.type = MTLHeapTypePlacement;
      hd.storageMode = MTLStorageModeShared;
      hd.size = heap_bytes;
      hd.maxCompatiblePlacementSparsePageSize = page_enum;
      heap = [g.dev newHeapWithDescriptor:hd];
      if (!heap) return false;
    }
    const size_t erows = (size_t)ext_blocks * KV_BLOCK;
    for (size_t i = 0; i < L.specs.size(); i++) {
      const core::CacheSpec& c = L.specs[i];
      if (!c.paged()) continue;
      for (int pass = 0; pass < 2; pass++) {
        if (pass && !c.scales) continue;
        const size_t rb = pass ? 4 : c.row_bytes(), pg = pass ? page_sc : page;
        std::vector<MTL4UpdateSparseBufferMappingOperation> ops;
        for (int h = 0; h < c.planes; h++) {
          MTL4UpdateSparseBufferMappingOperation op;
          op.mode = on ? MTLSparseTextureMappingModeMap : MTLSparseTextureMappingModeUnmap;
          op.bufferRange = NSMakeRange(((size_t)h * ns() + (size_t)e * erows) * rb / pg, erows * rb / pg);
          op.heapOffset = on ? rofs[i][(size_t)h * 2 + pass] / pg : 0;
          ops.push_back(op);
        }
        [q4 updateBufferMappings:(pass ? scales : data)[i].buf heap:heap operations:ops.data() count:ops.size()];
      }
    }
    [q4 signalEvent:ev value:++evv];
    if (![ev waitUntilSignaledValue:evv timeoutMS:30000]) { fprintf(stderr, "elastic KV: extent %d mapping timed out\n", e); abort(); }
    if (on) {
      heaps[e] = heap;
      views[e] = [heap newBufferWithLength:heap_bytes options:MTLResourceStorageModeShared offset:0];
      [rset addAllocation:heap];
      [rset commit];
    } else {
      [rset removeAllocation:heaps[e]];
      [rset commit];
      views[e] = nil;
      heaps[e] = nil;
    }
    return true;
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
    if (sparse) {  // elastic: the host reaches a block through its extent heap's view
      const size_t erows = (size_t)ext_blocks * KV_BLOCK;
      L.walk_block(b, ns(), [&](int s, bool sc, size_t off, size_t n) {
        const size_t rb = sc ? 4 : L.specs[s].row_bytes(), row = off / rb, h = row / ns(), rr = row % ns(), e = rr / erows;
        if (!views[e]) { fprintf(stderr, "elastic KV: block %d is in uncommitted extent %zu\n", b, e); abort(); }
        f((char*)views[e].contents + rofs[s][h * 2 + sc] + (rr - e * erows) * rb, n);
      });
      return;
    }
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

// Thin Metal wrapper: device, queue, pipeline cache, and dispatch helpers.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#include <cstdio>
#include <cstring>
#include <map>
#include <unordered_map>
#include <string>
#include <chrono>
#include <vector>
#include "../../core/config.h"

struct Gpu {
  id<MTLDevice> dev;
  id<MTLCommandQueue> queue;
  id<MTLLibrary> lib;
  std::map<std::string, id<MTLComputePipelineState>> psos;
  id<MTLResidencySet> resident = nil;  // every buffer, attached to the queue (RESIDENCY=1; default none)
  int cores = 80;  // GPU cores (IORegistry AGXAccelerator "gpu-core-count"); M6 12, M5 Pro 20, M5 Ultra 80
  // GPU neural accelerators (Apple10 family: M5 and later). Without them (M4 Pro, 2026-11-01) MLX's NAX kernels we
  // vendor (mlx_qmm, mlx_attn) compute wrong results at prefill sizes, so callers route around them. NAX_GPU=0/1
  // overrides the detection.
  bool nax = true;
  // Command buffers committed early in the current step (the GPU starts on them while the CPU encodes the rest; ~1,400
  // dispatches take ~1 ms to encode): CB_SPLIT commits and the step recorder's flushes (src/backend/metal/backend.h).
  // Whoever waits on the step's final buffer checks these for errors, then clears the list.
  std::vector<id<MTLCommandBuffer>> early;

  // KEEPWARM_MS: macOS unwires a residency set a few seconds after the queue goes quiet and then compresses its pages
  // (M5 Max, 128 GB, 91 GiB allocated: 60 s idle cost the next request 8 s). A 16-byte fill on the same queue keeps the
  // set wired. The timer lives as long as the process; command queues are thread safe.
  dispatch_source_t keepwarm_timer = nil;
  void start_keepwarm(int ms) {
    id<MTLBuffer> b = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    [resident addAllocation:b];
    [resident commit];
    id<MTLCommandQueue> q = queue;
    id<MTLResidencySet> set = resident;
    keepwarm_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    dispatch_source_set_timer(keepwarm_timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t)ms * NSEC_PER_MSEC), (uint64_t)ms * NSEC_PER_MSEC, NSEC_PER_MSEC * 100);
    dispatch_source_set_event_handler(keepwarm_timer, ^{
      @autoreleasepool {
        [set requestResidency];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
        [e fillBuffer:b range:NSMakeRange(0, 16) value:0];
        [e endEncoding];
        [cb commit];
      }
    });
    dispatch_resume(keepwarm_timer);
    fprintf(stderr, "inferd: KEEPWARM_MS=%d\n", ms);
  }

  explicit Gpu(const std::string& metallib) {
    dev = MTLCreateSystemDefaultDevice();
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
    if (svc) {
      CFTypeRef v = IORegistryEntryCreateCFProperty(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
      if (v) { CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &cores); CFRelease(v); }
      IOObjectRelease(svc);
    }
    nax = knob::on(KN::NAX_GPU, [dev supportsFamily:MTLGPUFamilyApple10]);
    queue = [dev newCommandQueue];
    NSError* err = nil;
    // Without a residency set each command buffer makes every buffer it binds resident on submission: at 16
    // sequences x 5-row speculative blocks that cost 81 ms per cycle before the GPU started (2026-10-30).
    // On by default with the Neural Engine split (ANE_UNITS): its per-layer hand-offs leave the GPU idle between
    // command buffers, and on the 32 GB M6 macOS then unwired the weights between layers (wired 8-15 GiB of ~23).
    const char* rs = knob::raw(KN::RESIDENCY);
    const char* au = knob::raw(KN::ANE_UNITS);
    // Also on by default without neural accelerators: on the M3 Ultra (2026-11-01) a 140 GiB KV pool without it made
    // every server step pay for the pool (4k follow-up 2.8 tok/s; 100 with the set; 77 with a 64 GiB pool and no set).
    const bool rs_on = rs ? atoi(rs) : (au && (atoi(au) > 0 || atoi(au) == -2)) || !nax;  // -2: the ane preset
    knob::note(KN::RESIDENCY, rs_on, !rs);
    if (rs_on) {  // otherwise opt-in on M5: no gain (16 x 6k spec, 2026-10-30)
      MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
      resident = [dev newResidencySetWithDescriptor:d error:&err];
      if (resident) { [resident requestResidency]; [queue addResidencySet:resident]; }
    }
    const char* kw = knob::raw(KN::KEEPWARM_MS);
    if (resident && kw && atoi(kw) > 0) start_keepwarm(atoi(kw));
    lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib.c_str()]] error:&err];
    if (!lib) { fprintf(stderr, "metallib %s: %s\n", metallib.c_str(), err.localizedDescription.UTF8String); exit(1); }
  }

  // Pipeline creations so far and the time spent in them (the warm-up reports these; PSO_LOG=1 logs each one).
  int pso_created = 0;
  double pso_ms = 0;
  static inline bool pso_log = knob::on(KN::PSO_LOG);
  void pso_note(const std::string& key, std::chrono::steady_clock::time_point t0) {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pso_created++;
    pso_ms += ms;
    if (pso_log) fprintf(stderr, "pso %s %.1f ms\n", key.c_str(), ms);
  }

  // MLX's vendored NAX kernels (NAXTile / tile_matmad_nax: quantized_nax.h, steel_attention_nax.h, gemm_nax.h,
  // fp_quantized_nax.h, and our attn_paged_nax built on them) compute wrong results on GPUs without neural accelerators
  // (M1-M4; the 35B-A3B's sorted MoE and 2..8-row attention, results/m4-35b-moe-fix-2026-11-21). Every route checks
  // g.nax; this is the backstop: such a pipeline is refused on a no-NAX GPU instead of returning garbage silently.
  // NAX_ON_NONAX=1 allows it (experiments). Our own matmul2d kernels (attn_mpp, attn_shared, w4a8, ...) are not listed.
  static bool mlx_nax_kernel(const std::string& n) {
    static const char* pre[] = {"mlx_qmm_b", "qmm_splitk_b", "mlx_gemm_", "mlx_attn_", "attn_paged_nax", "mlx_gqmm_b"};
    for (const char* p : pre)
      if (n.rfind(p, 0) == 0) return true;
    return n.find("_qmm_t_nax") != std::string::npos || n.find("_qmm_n_nax") != std::string::npos ||
           n.find("_gather_qmm_rhs_nax") != std::string::npos;
  }
  void nax_check(const std::string& name) {
    static const bool allow = knob::on(KN::NAX_ON_NONAX);
    if (!nax && !allow && mlx_nax_kernel(name)) {
      fprintf(stderr, "kernel %s is MLX-NAX code and computes wrong results on this GPU (no neural accelerators); "
                      "the route that picked it lacks a g.nax guard (NAX_ON_NONAX=1 overrides)\n", name.c_str());
      exit(1);
    }
  }

  id<MTLComputePipelineState> pso(const std::string& name) {
    auto it = psos.find(name);
    if (it != psos.end()) return it->second;
    nax_check(name);
    const auto t0 = std::chrono::steady_clock::now();
    NSError* err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
    if (!f) { fprintf(stderr, "no kernel %s\n", name.c_str()); exit(1); }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!p) { fprintf(stderr, "pso %s: %s\n", name.c_str(), err.localizedDescription.UTF8String); exit(1); }
    psos[name] = p;
    pso_note(name, t0);
    return p;
  }

  // Pipeline for a kernel specialised by boolean function constants {index, value}.
  id<MTLComputePipelineState> pso_fc(const std::string& name, const std::vector<std::pair<int, bool>>& fcs) {
    std::string key = name;
    for (auto& [i, v] : fcs) key += "_" + std::to_string(i) + (v ? "t" : "f");
    auto it = psos.find(key);
    if (it != psos.end()) return it->second;
    nax_check(name);
    const auto t0 = std::chrono::steady_clock::now();
    MTLFunctionConstantValues* cv = [MTLFunctionConstantValues new];
    for (auto& [i, v] : fcs) {
      bool b = v;
      [cv setConstantValue:&b type:MTLDataTypeBool atIndex:i];
    }
    NSError* err = nil;
    id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()] constantValues:cv error:&err];
    if (!f) { fprintf(stderr, "kernel %s: %s\n", name.c_str(), err.localizedDescription.UTF8String); exit(1); }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
    if (!p) { fprintf(stderr, "pso %s: %s\n", name.c_str(), err.localizedDescription.UTF8String); exit(1); }
    psos[key] = p;
    pso_names[(__bridge void*)p] = name;  // PROF_KERNELS names specialised dispatches by their kernel
    pso_note(key, t0);
    return p;
  }
  std::unordered_map<void*, std::string> pso_names;
  // Pipelines by the address of the kernel-name string (refactor P16): Enc::k(name) hashes a pointer and compares the
  // name with the one cached there (strcmp, no allocation) instead of building a std::string and walking the by-name
  // map. A name built in a reused buffer (snprintf on the stack) fails the compare and falls back to pso(name), which
  // then replaces the entry; string literals always hit.
  struct LitEntry { const char* name; id<MTLComputePipelineState> p; char text[64]; };
  std::unordered_map<const void*, LitEntry> lit_psos;
  id<MTLComputePipelineState> pso_ptr(const char* name) {
    auto it = lit_psos.find(name);
    if (it != lit_psos.end() && strcmp(it->second.text, name) == 0) return it->second.p;
    id<MTLComputePipelineState> p = pso(name);
    if (strlen(name) < sizeof(LitEntry::text)) {
      LitEntry& en = lit_psos[name];
      en.name = name, en.p = p;
      strcpy(en.text, name);
    }
    return p;
  }

  const bool pretouch = knob::on(KN::PRETOUCH);
  // weights_test --hash (loaders lane, 28 Nov): when set, every buffer alloc() makes is appended here, in order, so a
  // tool can hash what a model's constructor allocated and filled (host-only; nothing reads it on the served path).
  std::vector<id<MTLBuffer>>* track = nullptr;
  id<MTLBuffer> alloc(size_t bytes) {
    id<MTLBuffer> b = [dev newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
    if (!b) { fprintf(stderr, "alloc %zu bytes failed\n", bytes); exit(1); }
    if (track) track->push_back(b);
    if (knob::raw(KN::ALLOC_LOG) && bytes >= (1ull << 30)) fprintf(stderr, "alloc %.2f GiB\n", bytes / 1073741824.0);
    if (knob::raw(KN::ALLOC_LOG_MIB) && bytes >= (size_t)atof(knob::raw(KN::ALLOC_LOG_MIB)) * (1 << 20))
      fprintf(stderr, "alloc %.1f MiB (total %.2f GiB)\n", bytes / 1048576.0, dev.currentAllocatedSize / 1073741824.0);
    if (pretouch) {  // PRETOUCH=1: back every page now (a new buffer is zero: storing 0 keeps its contents)
      volatile char* p = (volatile char*)b.contents;
      const size_t pg = 16384, n = b.length;
      for (size_t i = 0; i < n; i += pg) p[i] = 0;
    }
    if (resident) { [resident addAllocation:b]; [resident commit]; }
    return b;
  }
  // With a residency set (RESIDENCY=1, needed once weights are hundreds of GiB: 2026-11-20, DeepSeek V4.1 on the 512 GB
  // Studio went 0.3 -> 8.6 tok/s), the set keeps every buffer alloc() made: a buffer dropped by its owner stays allocated.
  // So a model must not allocate per step (keep a scratch arena) and must release() per-request buffers when done.
  void release(id<MTLBuffer> b) {
    if (resident && b) { [resident removeAllocation:b]; [resident commit]; }
  }
};

// A buffer plus a byte offset: the unit every kernel argument is bound as.
struct BufRef {
  id<MTLBuffer> buf = nil;
  size_t off = 0;
  BufRef() = default;
  BufRef(id<MTLBuffer> b, size_t o = 0) : buf(b), off(o) {}
  BufRef at(size_t bytes) const { return BufRef(buf, off + bytes); }
  template <class T> T* ptr() const { return (T*)((char*)buf.contents + off); }
};

// Encodes kernels into one compute encoder. Dispatches run in order (serial dispatch type).
struct Enc {
  Gpu& g;
  id<MTLComputeCommandEncoder> e;
  // PROF_KERNELS=1 (profiling only): every dispatch runs alone in its own command buffer and its GPU time is added
  // to prof[name]. Ordering against the caller's own command buffer is not kept, so results may be wrong.
  static inline std::map<std::string, double>* prof = knob::raw(KN::PROF_KERNELS) ? new std::map<std::string, double> : nullptr;
  id<MTLCommandBuffer> pcb = nil;
  std::string pname;
  // Concurrent mode (opt-in, Enc(g, cb, true)): a concurrent-dispatch encoder with a buffer barrier after every
  // dispatch (the same ordering as serial) except inside phase sections (phases_begin .. phases_end), where the caller
  // places the barriers itself (bar()) and dispatches between two barriers may overlap. Used to run small per-sequence
  // kernels of many sequences side by side.
  bool conc = false, autobar = true;
  Enc(Gpu& g, id<MTLCommandBuffer> cb, bool concurrent = false) : g(g) {
    if (prof) { pcb = [g.queue commandBuffer]; e = [pcb computeCommandEncoder]; }
    else if (concurrent) { conc = true; e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; }
    else e = [cb computeCommandEncoder];
  }
  void bar() { if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
  void phases_begin() { autobar = false; }
  void phases_end() { bar(); autobar = true; }
  // Two chains of dispatches side by side, for code that is written one chain after the other. While `rec` points to a
  // chain, calls are kept there instead of encoded; beside(a, b) then encodes the n-th dispatch of both, a barrier, the
  // next of both, and so on. par(): the next dispatch joins the one before it. Dispatches that share a phase may not touch
  // what one of them writes, nor may the chains, and every dispatch binds all it reads.
  struct Op { char op; int i; size_t n, at; __unsafe_unretained id x; MTLSize a, b; };
  struct Chain { std::vector<Op> ops; std::vector<char> args; };
  Chain* rec = nullptr;
  Enc& par() { if (rec) rec->ops.push_back({'+'}); return *this; }
  bool play(const Chain& c, size_t& at) {  // the chain's next phase; false: it has no more
    const size_t from = at;
    while (at < c.ops.size()) {
      const Op& o = c.ops[at++];
      if (o.op == '+') continue;
      if (o.op == 'k') [e setComputePipelineState:o.x];
      else if (o.op == 'b') [e setBuffer:o.x offset:o.n atIndex:o.i];
      else if (o.op == 'a') [e setBytes:c.args.data() + o.at length:o.n atIndex:o.i];
      else {
        o.op == 'g' ? groups(o.a, o.b) : threads(o.a, o.b);
        if (at == c.ops.size() || c.ops[at].op != '+') break;
      }
    }
    return at > from;
  }
  void beside(Chain& a, Chain& b) {
    rec = nullptr;
    phases_begin();
    size_t i = 0, j = 0;
    while (play(a, i) | play(b, j)) bar();
    autobar = true;
    for (Chain* c : {&a, &b}) c->ops.clear(), c->args.clear();
  }
  void prof_flush() {
    [e endEncoding];
    [pcb commit];
    [pcb waitUntilCompleted];
    (*prof)[pname] += (pcb.GPUEndTime - pcb.GPUStartTime) * 1e3;
    pcb = [g.queue commandBuffer];
    e = [pcb computeCommandEncoder];
  }
  static inline std::map<std::string, uint64_t>* hist = knob::raw(KN::DISPATCH_HIST) ? new std::map<std::string, uint64_t> : nullptr;
  Enc& k(const char* name) {
    if (hist) (*hist)[name]++;
    if (prof) pname = name;
    return set(g.pso_ptr(name));
  }
  Enc& set(id<MTLComputePipelineState> p) {
    if (rec) rec->ops.push_back({'k', 0, 0, 0, p});
    else [e setComputePipelineState:p];
    return *this;
  }
  // A pipeline an op cached at its first use (refactor P16: per (op, shape bucket), no name built per call). `hist` is
  // the kernel name the dispatch histogram counts (the name the call site used to pass to k(name)); null for pipelines
  // with function constants, which k(pso) never counted.
  struct Pso { id<MTLComputePipelineState> p = nil; std::string hist; };
  Enc& k(const Pso& c) {
    if (hist && !c.hist.empty()) (*hist)[c.hist]++;
    if (prof && !c.hist.empty()) { pname = c.hist; return set(c.p); }
    return k(c.p);
  }
  Enc& k(id<MTLComputePipelineState> p) {
    if (prof || hist) {
      auto it = g.pso_names.find((__bridge void*)p);
      pname = it != g.pso_names.end() ? it->second : "(pipeline)";
      if (hist) (*hist)[pname]++;
    }
    return set(p);
  }
  Enc& buf(int i, const BufRef& r) {
    if (rec) rec->ops.push_back({'b', i, r.off, 0, r.buf});
    else [e setBuffer:r.buf offset:r.off atIndex:i];
    return *this;
  }
  template <class T> Enc& args(int i, const T& v) {
    if (!rec) { [e setBytes:&v length:sizeof(T) atIndex:i]; return *this; }
    rec->ops.push_back({'a', i, sizeof(T), rec->args.size()});
    rec->args.insert(rec->args.end(), (const char*)&v, (const char*)(&v + 1));
    return *this;
  }
  static inline uint64_t dispatches = 0;  // running count of kernel dispatches (profiling)
  void groups(MTLSize grid, MTLSize tg) {
    if (rec) { rec->ops.push_back({'g', 0, 0, 0, nil, grid, tg}); return; }
    dispatches++; [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    if (prof) prof_flush(); else if (conc && autobar) bar();
  }
  void threads(MTLSize grid, MTLSize tg) {
    if (rec) { rec->ops.push_back({'t', 0, 0, 0, nil, grid, tg}); return; }
    dispatches++; [e dispatchThreads:grid threadsPerThreadgroup:tg];
    if (prof) prof_flush(); else if (conc && autobar) bar();
  }
  void end() { [e endEncoding]; }
  // Continue on another command buffer (after the caller committed the current one).
  void restart(id<MTLCommandBuffer> cb) {
    if (!prof) e = conc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
  }
};

inline MTLSize S3(NSUInteger x, NSUInteger y = 1, NSUInteger z = 1) { return MTLSizeMake(x, y, z); }

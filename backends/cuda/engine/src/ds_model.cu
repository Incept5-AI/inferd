// DeepSeek V4.1 Flash: loader (EXL3 pack, tensor-parallel slices), forward, tensor-parallel plumbing. the development notes.
#include "ds_model.h"

#include <arpa/inet.h>
#include <dirent.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <nccl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <cerrno>
#include <deque>
#include <mutex>
#include <thread>
#include <fstream>
#include <set>
#include <sstream>

#include "ds_kernels.h"
#include "ds_mtp.h"  // [MTP]
#include "json.h"

using namespace ds;

namespace {
constexpr int CTL_MTP = 9;  // [MTP] a draft pass (after the snapshot tier's 6-8)
enum { CTL_STEP = 1, CTL_QUIT = 2, CTL_COPY_SLOT = 3, CTL_RESET_SLOT = 4, CTL_COPY_PAGE = 5, CTL_TIER_PUT = 6,
       CTL_TIER_GET = 7, CTL_TIER_DROP = 8, CTL_ENG_ROWS = 10, CTL_KNOB = 11 };

// Engram row-copy pool (DS_ENGRAM_POOL=<threads>, 2026-11-28). The rows are 256-byte reads at random offsets of two
// ~100 GB mmapped tables, i.e. page faults that go to the NVMe when cold: one thread manages ~4k/s, 64 in flight
// ~0.6M/s (results/ds-engram-fio-20261128). Batches are served in FIFO order; each worker takes chunks of a batch with
// an atomic cursor. The bytes copied are exactly those of the serial path (memcpy from the same mapping).
struct EngCopy {
  uint8_t* dst;
  const uint8_t* w;
  const uint8_t* s;
};
struct EngBatch {
  std::vector<EngCopy> v;
  std::atomic<size_t> next{0}, done{0};
  bool queued = false;
};
class EngPool {
 public:
  explicit EngPool(int n) {
    for (int i = 0; i < n; i++) th.emplace_back([this] { work(); });
  }
  void submit(EngBatch* b) {
    b->next = 0, b->done = 0, b->queued = true;
    if (b->v.empty()) return;
    std::lock_guard<std::mutex> g(mu);
    q.push_back(b);
    cv.notify_all();
  }
  void wait(EngBatch* b) {
    if (!b->queued) return;
    std::unique_lock<std::mutex> g(mu);
    cv_done.wait(g, [&] { return b->done.load() >= b->v.size(); });
    b->queued = false;
  }

 private:
  static constexpr size_t CH = 16;
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv, cv_done;
  std::deque<EngBatch*> q;
  void work() {
    for (;;) {
      EngBatch* b;
      {
        std::unique_lock<std::mutex> g(mu);
        cv.wait(g, [&] { return !q.empty(); });
        b = q.front();
      }
      // chunk: up to CH copies, but small batches spread over every thread (1 Dec: at B=1 a layer's 48 copies went
      // to 3 threads in chunks of 16, i.e. ~16 cold page faults in a row each, ~2 ms; one copy a thread overlaps them)
      const size_t n = b->v.size(), ch = std::max<size_t>(1, std::min(CH, n / th.size()));
      const size_t i0 = b->next.fetch_add(ch);
      if (i0 >= n) {  // exhausted: retire it from the queue (once) and look again
        std::lock_guard<std::mutex> g(mu);
        if (!q.empty() && q.front() == b) q.pop_front();
        continue;
      }
      const size_t i1 = std::min(n, i0 + ch);
      for (size_t i = i0; i < i1; i++) {
        const EngCopy& c = b->v[i];
        memcpy(c.dst, c.w, 256);
        memcpy(c.dst + 256, c.s, 8);
      }
      if (b->done.fetch_add(i1 - i0) + (i1 - i0) >= n) {
        std::lock_guard<std::mutex> g(mu);
        cv_done.notify_all();
      }
    }
  }
};
EngPool* eng_pool = nullptr;  // leaked (process lifetime), as fn_model's pool
EngBatch eng_batch[2];
double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
std::string slurp(const std::string& p) {
  std::ifstream f(p);
  if (!f) DIE("open %s", p.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
void xfer(int fd, void* buf, size_t n, bool snd) {
  char* b = (char*)buf;
  while (n) {
    ssize_t k = snd ? ::send(fd, b, n, MSG_NOSIGNAL) : ::recv(fd, b, n, MSG_WAITALL);
    if (k <= 0) DIE("tp control channel %s failed", snd ? "send" : "recv");
    b += k;
    n -= (size_t)k;
  }
}
// Parse one safetensors shard header into DsTensors.
void parse_shard(const std::string& path, std::map<std::string, DsTensor>& out, int* fd_out = nullptr) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) DIE("open %s", path.c_str());
  uint64_t hl = 0;
  if (pread(fd, &hl, 8, 0) != 8) DIE("read %s", path.c_str());
  std::string h(hl, '\0');
  if (pread(fd, h.data(), hl, 8) != (ssize_t)hl) DIE("read header %s", path.c_str());
  JVal j = JParse(h).parse();
  for (auto& [k, v] : j.o) {
    if (k == "__metadata__") continue;
    DsTensor t;
    t.fd = fd;
    t.dtype = v["dtype"].s;
    for (auto& d : v["shape"].a) t.shape.push_back((int64_t)d.n);
    t.off = 8 + hl + (size_t)v["data_offsets"].a[0].n;
    t.bytes = (size_t)(v["data_offsets"].a[1].n - v["data_offsets"].a[0].n);
    out[k] = t;
  }
  if (fd_out) *fd_out = fd;
}
}  // namespace

// ---------------------------------------------------------------- checkpoint access
const DsTensor& DsModel::T(const std::string& k) const {
  auto it = ck.find(k);
  if (it == ck.end()) DIE("missing tensor %s", k.c_str());
  return it->second;
}
void DsModel::read(const DsTensor& t, size_t off, size_t bytes, void* dst) {
  size_t done = 0;
  while (done < bytes) {
    ssize_t k = pread(t.fd, (char*)dst + done, bytes - done, (off_t)(t.off + off + done));
    if (k <= 0) DIE("pread");
    done += (size_t)k;
  }
  posix_fadvise(t.fd, (off_t)(t.off + off), (off_t)bytes, POSIX_FADV_DONTNEED);
}
template <typename X>
X* DsModel::up_plain(const std::string& k, const char* want, std::vector<void*>& al, size_t eo, size_t n) {
  const DsTensor& t = T(k);
  if (want && t.dtype != want) DIE("%s: dtype %s, expected %s", k.c_str(), t.dtype.c_str(), want);
  const size_t total = t.bytes / sizeof(X);
  if (!n) n = total - eo;
  if (eo + n > total) DIE("%s: slice out of range", k.c_str());
  X* d = dalloc<X>(n);
  al.push_back(d);
  for (size_t done = 0; done < n * sizeof(X);) {
    const size_t c = std::min(staging_bytes, n * sizeof(X) - done);
    read(t, eo * sizeof(X) + done, c, staging);
    CK(cudaMemcpy((char*)d + done, staging, c, cudaMemcpyHostToDevice));
    done += c;
  }
  weight_bytes += n * sizeof(X);
  return d;
}
// [MTP] the drafter (ds_mtp.cu) loads through these
template bf16* DsModel::up_plain<bf16>(const std::string&, const char*, std::vector<void*>&, size_t, size_t);
template half* DsModel::up_plain<half>(const std::string&, const char*, std::vector<void*>&, size_t, size_t);
float* DsModel::up_f32(const std::string& k, std::vector<void*>& al, size_t eo, size_t n) {
  const DsTensor& t = T(k);
  if (t.dtype == "F32") return up_plain<float>(k, "F32", al, eo, n);
  // bf16 / f16 -> f32 on the host
  const size_t total = t.bytes / 2;
  if (!n) n = total - eo;
  std::vector<uint16_t> raw(n);
  read(t, eo * 2, n * 2, raw.data());
  std::vector<float> f(n);
  for (size_t i = 0; i < n; i++) {
    if (t.dtype == "BF16") {
      uint32_t u = (uint32_t)raw[i] << 16;
      memcpy(&f[i], &u, 4);
    } else if (t.dtype == "F16") {
      __half_raw r;
      r.x = raw[i];
      f[i] = __half2float(__half(r));
    } else {
      DIE("%s: dtype %s", k.c_str(), t.dtype.c_str());
    }
  }
  float* d = dalloc<float>(n);
  al.push_back(d);
  CK(cudaMemcpy(d, f.data(), n * 4, cudaMemcpyHostToDevice));
  weight_bytes += n * 4;
  return d;
}

// One EXL3 linear (or E of them: names fmt % (lo_e + e) when fmt is given) with an optional tensor-parallel slice of
// its output columns (NCOL) or input rows (KROW) [lo, lo + len), on whole 128-blocks.
X3W DsModel::up_x3(const std::string& p, Split sp, int lo, int len, std::vector<void*>& al, int E,
                   const std::string& fmt) {
  auto name = [&](int e) {
    if (fmt.empty()) return p;
    char b[256];
    snprintf(b, sizeof b, fmt.c_str(), e);
    return std::string(b);
  };
  const int lo_e = fmt.empty() ? 0 : (sp == WHOLE ? lo : 0);
  if (!has(name(lo_e) + ".trellis") && has(name(lo_e) + ".weight")) {
    // 15 Dec: the 1214 EXL3 packs (exllamav3 1.6.7 / 1.7.1) keep some small linears unquantized: F16 [N][K] (out x in).
    // Loaded transposed to [K][N] for x3_linear's dense path.
    const DsTensor& t = T(name(lo_e) + ".weight");
    if (t.dtype != "F16" || t.shape.size() != 2) DIE("%s.weight: %s, expected F16 [N][K]", name(lo_e).c_str(), t.dtype.c_str());
    if (!fmt.empty() || E != 1 || sp != WHOLE) DIE("%s: a dense F16 linear cannot be sliced or grouped", p.c_str());
    X3W w;
    w.N = (int)t.shape[0], w.K = (int)t.shape[1];
    if (w.K % 128 || w.N % 128) DIE("%s: dense K %d / N %d not multiples of 128", p.c_str(), w.K, w.N);
    std::vector<uint16_t> a((size_t)w.N * w.K), b((size_t)w.K * w.N);
    read(t, 0, a.size() * 2, a.data());
    for (int n = 0; n < w.N; n++)
      for (int k = 0; k < w.K; k++) b[(size_t)k * w.N + n] = a[(size_t)n * w.K + k];
    half* d = dalloc<half>(b.size());
    al.push_back(d);
    CK(cudaMemcpy(d, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
    w.dw = d;
    weight_bytes += b.size() * 2;
    return w;
  }
  const DsTensor& t0 = T(name(lo_e) + ".trellis");
  if (t0.dtype != "I16" || t0.shape.size() != 3 || t0.shape[2] % 8) DIE("%s: bad trellis", name(lo_e).c_str());
  // half-bits: 16 * bits u16 per tile, 40 = 2.5 bits (exllamav3 1.7.1 half-integer rates, mul1 only)
  const int KT = (int)t0.shape[0], NT = (int)t0.shape[1], hb = (int)t0.shape[2] / 8;
  if (!has(name(lo_e) + ".mul1")) DIE("%s: only the mul1 codebook is supported", name(lo_e).c_str());
  X3W w;
  w.bits = hb / 2;
  w.hb = hb;
  w.E = E;
  w.K = KT * 16;
  w.N = NT * 16;
  int k0 = 0, n0 = 0;
  if (sp == NCOL) {
    if (lo % 128 || len % 128 || lo + len > w.N) DIE("%s: bad column slice", p.c_str());
    n0 = lo, w.N = len;
  } else if (sp == KROW) {
    if (lo % 128 || len % 128 || lo + len > w.K) DIE("%s: bad row slice", p.c_str());
    k0 = lo, w.K = len;
  }
  const size_t tb = (size_t)16 * hb;  // bytes per tile
  const size_t per = w.tr_stride() * 4;
  uint32_t* dtr = dalloc<uint32_t>(w.tr_stride() * E);
  half* dsu = dalloc<half>((size_t)E * w.K);
  half* dsv = dalloc<half>((size_t)E * w.N);
  al.push_back(dtr), al.push_back(dsu), al.push_back(dsv);
  for (int e = 0; e < E; e++) {
    const std::string nm = name(lo_e + e);
    const DsTensor& tt = T(nm + ".trellis");
    if ((int)tt.shape[0] != KT || (int)tt.shape[1] != NT || (int)tt.shape[2] != hb * 8)
      DIE("%s: shape differs from its group", nm.c_str());
    char* dst = (char*)(dtr + w.tr_stride() * e);
    if (sp == NCOL) {
      const size_t row_bytes = NT * tb, take = (size_t)(w.N / 16) * tb;
      const int rows_per = std::max<int>(1, (int)(staging_bytes / 2 / row_bytes));
      for (int r0 = 0; r0 < KT; r0 += rows_per) {
        const int nr = std::min(rows_per, KT - r0);
        read(tt, (size_t)r0 * row_bytes, nr * row_bytes, staging);
        uint8_t* pk = staging + staging_bytes / 2;
        for (int r = 0; r < nr; r++) memcpy(pk + r * take, staging + r * row_bytes + (size_t)(n0 / 16) * tb, take);
        CK(cudaMemcpy(dst + (size_t)r0 * take, pk, nr * take, cudaMemcpyHostToDevice));
      }
    } else {
      const size_t off = (size_t)(k0 / 16) * NT * tb;
      for (size_t done = 0; done < per;) {
        const size_t c = std::min(staging_bytes, per - done);
        read(tt, off + done, c, staging);
        CK(cudaMemcpy(dst + done, staging, c, cudaMemcpyHostToDevice));
        done += c;
      }
    }
    const DsTensor& su = T(nm + ".suh");
    const DsTensor& sv = T(nm + ".svh");
    if (su.dtype != "F16" || sv.dtype != "F16") DIE("%s: suh / svh not F16", nm.c_str());
    read(su, (size_t)k0 * 2, (size_t)w.K * 2, staging);
    CK(cudaMemcpy(dsu + (size_t)e * w.K, staging, (size_t)w.K * 2, cudaMemcpyHostToDevice));
    read(sv, (size_t)n0 * 2, (size_t)w.N * 2, staging);
    CK(cudaMemcpy(dsv + (size_t)e * w.N, staging, (size_t)w.N * 2, cudaMemcpyHostToDevice));
  }
  w.tr = dtr, w.suh = dsu, w.svh = dsv;
  weight_bytes += per * E + (size_t)E * (w.K + w.N) * 2;
  return w;
}

// ---------------------------------------------------------------- load
void DsModel::load(const std::string& dir, const std::string& rel, const std::string& meta, int max_rows_,
                   int max_logits_, int max_slots_, int max_ctx_, int n_snap_, int n_pages_) {
  const double t0 = now_s();
  max_rows = max_rows_, max_logits = max_logits_, max_slots = max_slots_, max_ctx = max_ctx_, n_snap = n_snap_;
  const int nst = max_slots + n_snap;  // state slots
  slot_len.assign(nst, 0);
  stream = env_int("DS_STREAM", 0) != 0;
  run_layers = env_int("DS_LAYERS", NL);
  world = env_int("DS_WORLD", 1);
  rank = env_int("DS_RANK", 0);
  if (world != 1 && world != 2) DIE("DS_WORLD must be 1 or 2");
  if (stream && world != 1) DIE("DS_STREAM needs DS_WORLD=1");
  rows_cap = max_rows;
  if (env_int("DS_CONE", 1) && !stream) {  // default on since 29 Nov (byte gates 4k-64k, ragged, served legs)
    cone_mid = 20;  // the ratio-1 midpoint: layers 20.. read layer 20's compressed rows and their own window
    cone_rows = WIN + (NL - 1 - cone_mid) * (WIN - 1);
    cone_ring = (cone_rows + 31) / 32 * 32;
    n_tails = env_int("DS_CONE_TAILS", 4);
    rows_cap = max_rows + env_int("DS_CONE_EXTRA", 512);
    fprintf(stderr, "ds: DS_CONE: layers %d.. run on a prompt chunk's last %d rows; %d tail rings, rows after the "
            "midpoint <= %d\n", cone_mid, cone_rows, n_tails, rows_cap);
  }
  Hl = H / world, OGl = OG / world, Il = INTER / world, Vl = VOC / world;
  if (VOC % (128 * world)) DIE("vocabulary not divisible");
  // config
  JVal cfg = JParse(slurp(dir + "/config.json")).parse();
  const JVal& c = cfg["text_config"];
  auto chk = [&](const char* k, long v) {
    if (c[k].i() != v) DIE("config %s = %ld, expected %ld", k, c[k].i(), v);
  };
  chk("hidden_size", D), chk("num_hidden_layers", NL), chk("num_attention_heads", H), chk("head_dim", HD);
  chk("q_lora_rank", QL), chk("o_lora_rank", OL), chk("o_groups", OG), chk("sliding_window", WIN);
  chk("n_routed_experts", NE), chk("num_experts_per_tok", TOPK), chk("moe_intermediate_size", INTER);
  chk("index_n_heads", IH), chk("index_head_dim", ID), chk("index_topk", ITOPK), chk("vocab_size", VOC);
  chk("candidate_source_layer_id", 20), chk("candidate_topk_blocks", CBLK), chk("candidate_block_size", CBS);
  chk("hc_mult", HC), chk("hc_sinkhorn_iters", HCI);
  for (int l = 0; l < NL; l++) ratio[l] = (int)c["compress_ratios"].a[l].n;
  std::vector<int> kvs, ids;
  for (auto& v : c["kv_source_layer_ids"].a) kvs.push_back((int)v.n);
  for (auto& v : c["index_source_layer_ids"].a) ids.push_back((int)v.n);
  if (kvs != std::vector<int>{2, 8, 14, 20}) DIE("unexpected kv_source_layer_ids");
  L.assign(NL, DsLayer());
  for (int l = 0; l < NL; l++) {
    DsLayer& y = L[l];
    y.ratio = ratio[l];
    for (int i = 0; i < NSRC; i++)
      if (kvs[i] <= l) y.kvslot = i, y.src = kvs[i];
    for (int s : ids)
      if (s <= l) y.isrc = s;
    if (!y.ratio) y.kvslot = y.src = y.isrc = -1;
    y.kv_owner = y.ratio && y.src == l;
    y.idx_owner = y.ratio && y.isrc == l;
    y.cand_src = l == 20;
    y.use_cand = y.idx_owner && l > 20;
    y.engram = l == 1 || l == 14;
  }
  // shards
  JVal idx = JParse(slurp(dir + "/model.safetensors.index.json")).parse();
  std::map<std::string, int> shards;
  for (auto& [k, v] : idx["weight_map"].o) shards[v.s] = 1;
  for (auto& [f, _] : shards) parse_shard(dir + "/" + f, ck);
  staging_bytes = 64 << 20;
  CK(cudaMallocHost(&staging, staging_bytes));
  // Engram tables: mmapped release shards
  {
    DIR* d = opendir(rel.c_str());
    if (!d) DIE("opendir %s", rel.c_str());
    std::vector<std::string> fs;
    while (dirent* e = readdir(d)) {
      std::string f = e->d_name;
      if (f.size() > 12 && f.substr(f.size() - 12) == ".safetensors") fs.push_back(rel + "/" + f);
    }
    closedir(d);
    for (auto& f : fs) {
      std::map<std::string, DsTensor> m;
      int fd = -1;
      parse_shard(f, m, &fd);
      for (int i = 0; i < 2; i++) {
        const std::string k = "layers." + std::to_string(eng_layers[i]) + ".engram.embed.";
        if (!m.count(k + "weight")) continue;
        struct stat sb;
        fstat(fd, &sb);
        void* p = mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) DIE("mmap %s", f.c_str());
        madvise(p, sb.st_size, MADV_RANDOM);
        const DsTensor& w = m[k + "weight"];
        const DsTensor& s = m[k + "scale"];
        if (w.dtype != "F8_E4M3" || w.shape[1] != ENG_DIM || s.shape[1] != ENG_DIM / 32 ||
            (s.dtype != "F8_E8M0" && s.dtype != "U8") || w.bytes != (size_t)w.shape[0] * ENG_DIM ||
            s.bytes != (size_t)w.shape[0] * (ENG_DIM / 32) || s.shape[0] != w.shape[0])
          DIE("Engram table layout (%s %s)", w.dtype.c_str(), s.dtype.c_str());
        etab[i].w = (const uint8_t*)p + w.off;
        etab[i].s = (const uint8_t*)p + s.off;
        etab[i].rows = w.shape[0];
      }
    }
    for (int i = 0; i < 2; i++)
      if (!etab[i].w) DIE("Engram table of layer %d not found in %s", eng_layers[i], rel.c_str());
  }
  // Engram hashing tables (tools/ds_meta.py)
  {
    std::string b = slurp(meta);
    if (b.compare(0, 8, "DSMETA01")) DIE("%s: not a ds_meta file", meta.c_str());
    const char* p = b.data() + 8;
    int hdr[6];
    memcpy(hdr, p, 24);
    p += 24;
    if (hdr[0] != VOC || hdr[3] != 2 || hdr[4] != 4 || hdr[5] != 8) DIE("ds_meta: unexpected layout");
    pad_cid = hdr[2];
    int lays[2];
    memcpy(lays, p, 8);
    p += 8;
    if (lays[0] != 1 || lays[1] != 14) DIE("ds_meta: Engram layers");
    int64_t rows[2];
    memcpy(rows, p, 16);
    p += 16;
    for (int i = 0; i < 2; i++)
      if (rows[i] != etab[i].rows) DIE("ds_meta: table rows differ from the checkpoint");
    tmap.resize(VOC);
    memcpy(tmap.data(), p, VOC * 4);
    p += VOC * 4;
    memcpy(mult, p, sizeof mult);
    p += sizeof mult;
    memcpy(prime, p, sizeof prime);
    p += sizeof prime;
    memcpy(eoff, p, sizeof eoff);
  }
  // paged compressed rows + index keys (30 Nov)
  max_pages = cdiv(max_ctx + 1, PG);
  kv8 = env_int("DS_KV8", env_int("DS_FAST", 0)) != 0;  // fast preset (DS_FAST=1) only, bit-changing: ds_model.h
  page_bytes = 0;
  for (int i = 0; i < NSRC; i++) {
    rpp[i] = PG / ratio[kv_src_l[i]];
    page_bytes += (size_t)rpp[i] * (prow_b() + ID * 2);
  }
  if (n_pages_ > 0) n_pages = n_pages_;
  else if (n_pages_ == 0) n_pages = max_slots * max_pages;  // ds_check: identity block table
  else if (getenv("KV_MB"))  // ds-conc (15 Dec): the pool in MiB, for budgets between whole GiB (KV_GB's unit)
    n_pages = (int)std::min<size_t>(((size_t)env_int("KV_MB", 8192) << 20) / page_bytes, 1 << 30);
  else if (getenv("KV_GB")) n_pages = (int)std::min<size_t>(((size_t)env_int("KV_GB", 8) << 30) / page_bytes, 1 << 30);
  else n_pages = nst * max_pages;  // the old capacity: every live and snapshot slot at MAX_CTX
  tp_init();
  if (world > 1) {  // rank 1 addresses rank 0's page ids: same pool size on both
    if (rank == 0) xfer(ctl, &n_pages, sizeof n_pages, true);
    else xfer(ctl, &n_pages, sizeof n_pages, false);
    int k8 = kv8;  // DS_KV8 must be the same on both ranks (the pages' layout)
    if (rank == 0) xfer(ctl, &k8, sizeof k8, true);
    else xfer(ctl, &k8, sizeof k8, false);
    if (k8 != (int)kv8) DIE("DS_KV8 differs between the ranks (rank 0: %d)", k8);
  }
  tier_init();
  h_block_table.assign((size_t)max_slots * max_pages, 0);
  if (n_pages >= max_slots * max_pages)  // identity (ds_check; the scheduler rewrites a slot's row at admission)
    for (size_t i = 0; i < h_block_table.size(); i++) h_block_table[i] = (int)i;
  // global weights
  std::vector<void*> gal;
  embed = up_plain<bf16>("embed.weight", "BF16", gal);
  final_norm = up_plain<bf16>("norm.weight", "BF16", gal);
  head = up_x3("head", world > 1 ? NCOL : WHOLE, rank * Vl, Vl, gal);
  if (!stream)
    for (int l = 0; l < run_layers; l++) load_layer(l);
  // state
  ring = dalloc<bf16>((size_t)NL * nst * RING * HD);
  CK(cudaMemset(ring, 0, (size_t)NL * nst * RING * HD * 2));  // DS_CONE: rows outside the cone may read unwritten slots
  cslot.assign(nst, ConeSlot{});
  if (cone_mid > 0) {
    tail_owner.assign(n_tails, -1);
    tail_st = dalloc<bf16>((size_t)n_tails * cone_ring * HC * D);
    tail_mix = dalloc<float>((size_t)n_tails * cone_ring * NMIX);
  }
  for (int i = 0; i < NSRC; i++) {
    pool[i] = reinterpret_cast<bf16*>(dalloc<uint8_t>((size_t)n_pages * rpp[i] * prow_b()));
    ikey[i] = dalloc<bf16>((size_t)n_pages * rpp[i] * ID);
  }
  pend_kv = dalloc<float>((size_t)3 * nst * HD);
  pend_sc = dalloc<float>((size_t)3 * nst * HD);
  eng_hist.assign(nst, std::vector<int>());
  // RoPE tables (as tools/ds_ref.py: fp32 phases, fp64 trig)
  {
    auto inv = [&](bool comp) {
      std::vector<float> f(RD / 2);
      const double theta = comp ? c["compress_rope_theta"].f() : c["rope_theta"].f();
      for (int i = 0; i < RD / 2; i++) f[i] = (float)(1.0 / (double)(float)std::pow(theta, (double)(2 * i) / RD));
      if (comp) {
        const JVal& rs = c["rope_scaling"];
        const double factor = rs["factor"].f(), bfast = rs["beta_fast"].f(32), bslow = rs["beta_slow"].f(1),
                     orig = rs["original_max_position_embeddings"].f();
        auto cdim = [&](double r) { return RD * std::log(orig / (r * 2 * 3.141592653589793)) / (2 * std::log(theta)); };
        const double lo = std::max(std::floor(cdim(bfast)), 0.0), hi = std::min(std::ceil(cdim(bslow)), (double)RD - 1);
        for (int i = 0; i < RD / 2; i++) {
          const float ramp = (float)(((float)i - (float)lo) / (float)std::max(hi - lo, 1e-3));
          const float smooth = 1.f - std::min(std::max(ramp, 0.f), 1.f);
          f[i] = f[i] / (float)factor * (1.f - smooth) + f[i] * smooth;
        }
      }
      return f;
    };
    for (int comp = 0; comp < 2; comp++) {
      const std::vector<float> iv = inv(comp);
      std::vector<float> tab((size_t)(max_ctx + 1) * 64);
      for (int p = 0; p <= max_ctx; p++)
        for (int i = 0; i < 32; i++) {
          const double ph = (double)((float)p * iv[i]);
          tab[(size_t)p * 64 + i] = (float)std::cos(ph);
          tab[(size_t)p * 64 + 32 + i] = (float)std::sin(ph);
        }
      float* d = dalloc<float>(tab.size());
      CK(cudaMemcpy(d, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice));
      (comp ? rope_comp : rope_main) = d;
    }
  }
  // step tables + scratch
  const int R = rows_cap, P = R * TOPK;  // rows_cap: the rows after the midpoint (DS_CONE), else max_rows
  // step tables: row / sequence tables, then the step's page lists (at most max_pages per sequence)
  tab_ints = (size_t)8 * R + 10 * (max_slots + 2) + max_logits + 64 + (size_t)max_slots * max_pages;
  d_tab = dalloc<int>(tab_ints);
  CK(cudaMallocHost(&h_tab, tab_ints * 4));
  d_tab2 = dalloc<int>(tab_ints);
  CK(cudaMallocHost(&h_tab2, tab_ints * 4));
  if (env_int("DS_CONE_SHRINK", 0)) {
    tab3_ints = (size_t)2 * R + 2 * (max_slots + 2) + max_logits + 64;
    d_tab3 = dalloc<int>(tab3_ints * NL);
    CK(cudaMallocHost(&h_tab3, tab3_ints * NL * 4));
  }
  d_imgf = dalloc<int>((size_t)2 * R);  // image-row flags (ds-vision): the step's rows, the rows after the cone
  CK(cudaMallocHost(&h_imgf, (size_t)2 * R * 4));
  hs = dalloc<bf16>((size_t)R * HC * D);
  x = dalloc<bf16>((size_t)R * D);
  xn = dalloc<bf16>((size_t)max_logits * D);
  qa = dalloc<bf16>((size_t)R * QL);
  qr = dalloc<bf16>((size_t)R * QL);
  q = dalloc<bf16>((size_t)R * Hl * HD);
  o = dalloc<bf16>((size_t)R * Hl * HD);
  kvw = dalloc<bf16>((size_t)R * HD);
  oa = dalloc<bf16>((size_t)R * OGl * OL);
  qi = dalloc<bf16>((size_t)R * IH * ID);
  lat = dalloc<bf16>((size_t)R * HD);
  ekv = dalloc<bf16>((size_t)R * (HC + 1) * D);
  eemb = dalloc<bf16>((size_t)R * ENG_K);
  g = dalloc<bf16>((size_t)P * Il);
  u = dalloc<bf16>((size_t)P * Il);
  act = dalloc<bf16>((size_t)P * Il);
  att = dalloc<float>((size_t)R * D);
  ffn = dalloc<float>((size_t)R * D);
  mix = dalloc<float>((size_t)2 * R * NMIX);
  hc_tmp = dalloc<float>((size_t)R * NMIX);  // DS_HC_SPLIT: one row's 24 mixes
  ckv = dalloc<float>((size_t)R * HD);
  csc = dalloc<float>((size_t)R * HD);
  iw = dalloc<float>((size_t)R * IH);
  max_keys = max_ctx;
  // index scores: a tile of rows at a time (attention()), so the scratch is DS_ISC_MB (default 256), not rows x MAX_CTX
  // (2.7 GiB at 256k, 10.7 GiB at 1M before 30 Nov). At least one row of max_keys; no more than every row at once.
  {
    const size_t row = ((size_t)max_keys + 1 + 63) / 64 * 64, budget = (size_t)env_int("DS_ISC_MB", 256) << 18;
    isc_elems = std::min((size_t)R * row, std::max(budget, row));
    isc = dalloc<float>(isc_elems);
  }
  rlog = dalloc<float>((size_t)R * NE);
  wts = dalloc<float>((size_t)R * TOPK * 2);  // [P] route weights | [P] pair weights
  ye = dalloc<float>((size_t)P * D);
  // Logits (ds-conc, 15 Dec): rank 0 writes its vocabulary half straight into `logits` (row stride VOC) and receives
  // rank 1's half into the MoE scratch `ye` (free by then), so no [max_logits][VOC] gather buffer is needed; rank 1
  // keeps only its half (`ltmp`, [max_logits][Vl]) and no full logits. Was ltmp [max_logits][VOC] on both ranks plus
  // logits on both (~0.46 GiB a rank at 64 sequences x block 6). The same values in the same places: bit-identical.
  // rank 0's receive buffer: the MoE scratch when it is large enough (the server), else its own (ds_check's big KEEP)
  ltmp = world > 1 && (rank > 0 || (size_t)P * D < (size_t)max_logits * Vl) ? dalloc<float>((size_t)max_logits * Vl)
                                                                             : nullptr;
  logits = world == 1 || rank == 0 ? dalloc<float>((size_t)max_logits * VOC) : nullptr;
  topk = dalloc<int>((size_t)R * ITOPK);
  sel = dalloc<int>((size_t)P * 2);  // sel | pos_of
  cnt = dalloc<int>(NE);
  offs = dalloc<int>(NE);
  pair_row = dalloc<int>(P);
  pair_e = dalloc<int>(P);
  njobs = dalloc<int>(1);
  jobs = dalloc<X3Job>(NE + 1);
  cand_ld = cdiv(max_keys / CBS + 1, 32);  // 32-bit words per row, one bit per block of 8 keys
  cand = dalloc<uint32_t>((size_t)R * cand_ld);
  d_argmax = dalloc<int>(max_logits);
  h_argmax.resize(max_logits);
  xh1 = dalloc<half>((size_t)2 * P * D);  // xh3 right after it (DS_MOE_FUSE13 reads both as one 2P-row input)
  xh3 = xh1 + (size_t)P * D;
  jobs13 = dalloc<X3Job>(2 * (NE + 1));
  njobs13 = dalloc<int>(1);
  part2_elems = (size_t)std::max(P * D, 16 * 96 * D);
  part2 = dalloc<float>(part2_elems);
  xs.xh_elems = (size_t)R * std::max(OG * OL, ENG_K);
  xs.xh = dalloc<half>(xs.xh_elems);
  xs.part_elems = std::max((size_t)R * std::max({(size_t)Hl * HD, (size_t)(HC + 1) * D}), (size_t)16 * 64 * D * 2);
  xs.part_elems = std::max(xs.part_elems, (size_t)64 * Vl);
  xs.part = dalloc<float>(xs.part_elems);
  xs.wq_elems = std::max({(size_t)QL * Hl * HD, (size_t)ENG_K * (HC + 1) * D, (size_t)OGl * OL * D});
  xs.wq = dalloc<half>(xs.wq_elems);
  xs.job = dalloc<X3Job>(1);
  {  // DS_FUSE_SMALL tables: iota (wo_a group per row), dual jobs {0, 0, M}, {1, M, M}, group jobs {g, g, 1}
    std::vector<int> io(64);
    for (int i = 0; i < 64; i++) io[i] = i;
    d_iota = dalloc<int>(64);
    CK(cudaMemcpy(d_iota, io.data(), 64 * 4, cudaMemcpyHostToDevice));
    std::vector<X3Job> dj(130), gj(OG);
    for (int m = 0; m <= 64; m++) dj[2 * m] = X3Job{0, 0, m}, dj[2 * m + 1] = X3Job{1, m, m};
    for (int g = 0; g < OG; g++) gj[g] = X3Job{g, g, 1};
    dual_jobs = dalloc<X3Job>(130);
    grp_jobs = dalloc<X3Job>(OG);
    CK(cudaMemcpy(dual_jobs, dj.data(), 130 * sizeof(X3Job), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(grp_jobs, gj.data(), OG * sizeof(X3Job), cudaMemcpyHostToDevice));
  }
  {  // dense row jobs {0, 0, M} for M <= 64 (capture-safe x3_linear launches, DS_GRAPH)
    std::vector<X3Job> dj(65);
    for (int m = 0; m <= 64; m++) dj[m] = X3Job{0, 0, m};
    X3Job* d = dalloc<X3Job>(65);
    CK(cudaMemcpy(d, dj.data(), 65 * sizeof(X3Job), cudaMemcpyHostToDevice));
    xs.dense_jobs = d;
  }
  CK(cudaMallocHost(&h_erows, (size_t)2 * R * ENG_COLS * (ENG_DIM + 8)));
  d_erows = dalloc<uint8_t>((size_t)2 * R * ENG_COLS * (ENG_DIM + 8));
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  spec_alloc();  // [MTP] verify-block state
  if (env_int("DS_MTP", 0) && !stream) {  // [MTP] the DSpark drafter (every rank)
    mtp = new DsMtp(*this);
    mtp->load(dir);
  }
  CK(cudaDeviceSynchronize());
  fprintf(stderr, "ds: loaded in %.1f s: world %d rank %d, weights %.2f GiB, device %.2f GiB, %s; pages %d x %d "
          "positions (%.2f GiB), max_ctx %d, %d live + %d snapshot slots\n", now_s() - t0, world, rank,
          weight_bytes / 1073741824.0, DevMem::total() / 1073741824.0, stream ? "streaming layers" : "resident", n_pages,
          PG, (double)n_pages * page_bytes / 1073741824.0, max_ctx, max_slots, n_snap);
}

void DsModel::load_layer(int l) {
  DsLayer& y = L[l];
  if (y.loaded) return;
  auto& al = y.allocs;
  const std::string P = "layers." + std::to_string(l) + ".";
  y.attn_norm = up_plain<bf16>(P + "attn_norm.weight", "BF16", al);
  y.ffn_norm = up_plain<bf16>(P + "ffn_norm.weight", "BF16", al);
  for (int s = 0; s < 2; s++) {
    const std::string sn = s ? "ffn" : "attn";
    y.hc_fn[s] = up_f32(P + "hc_" + sn + "_fn", al);
    y.hc_scale[s] = up_f32(P + "hc_" + sn + "_scale", al);
    y.hc_base[s] = up_f32(P + "hc_" + sn + "_base", al);
  }
  y.q_norm = up_plain<bf16>(P + "attn.q_norm.weight", "BF16", al);
  y.kv_norm = up_plain<bf16>(P + "attn.kv_norm.weight", "BF16", al);
  y.wq_a = up_x3(P + "attn.wq_a", WHOLE, 0, 0, al);
  y.wq_b = up_x3(P + "attn.wq_b", world > 1 ? NCOL : WHOLE, rank * Hl * HD, Hl * HD, al);
  y.wkv = up_x3(P + "attn.wkv", WHOLE, 0, 0, al);
  y.wo_a = up_x3(P + "attn.wo_a", WHOLE, rank * OGl, 0, al, OGl, P + "attn.wo_a.slice.%d");
  y.wo_b = up_x3(P + "attn.wo_b", world > 1 ? KROW : WHOLE, rank * OGl * OL, OGl * OL, al);
  y.sink = up_f32(P + "attn.attn_sink", al, (size_t)rank * Hl, Hl);
  if (y.kv_owner) {
    y.c_wkv = up_x3(P + "attn.compressor.wkv", WHOLE, 0, 0, al);
    if (y.ratio > 1) y.c_wgate = up_x3(P + "attn.compressor.wgate", WHOLE, 0, 0, al);
    y.c_norm = up_plain<bf16>(P + "attn.compressor.norm.weight", "BF16", al);
    if (has(P + "attn.compressor.ape")) {  // 1214 packs (exllamav3's port): an absolute position term, all zeros there
      const DsTensor& ta = T(P + "attn.compressor.ape");
      if (ta.dtype != "F32") DIE("%sattn.compressor.ape: %s", P.c_str(), ta.dtype.c_str());
      std::vector<float> v(ta.bytes / 4);
      read(ta, 0, ta.bytes, v.data());
      for (float f : v)
        if (f != 0.f) DIE("%sattn.compressor.ape is not zero: not supported", P.c_str());
    }
    y.i_wk = up_x3(P + "attn.indexer.wk", WHOLE, 0, 0, al);
    y.i_knorm = up_plain<bf16>(P + "attn.indexer.k_norm.weight", "BF16", al);
  }
  if (y.idx_owner) {
    y.i_wq_b = up_x3(P + "attn.indexer.wq_b", WHOLE, 0, 0, al);
    y.i_wp = up_plain<half>(P + "attn.indexer.weights_proj.weight", "F16", al);
  }
  y.gate_w = up_plain<half>(P + "ffn.gate.weight", "F16", al);
  y.gate_b = up_f32(P + "ffn.gate.bias", al);
  if (has(P + "ffn.gate.bias_vl")) {  // image rows select experts with this bias (weights stay unbiased)
    const DsTensor &tb = T(P + "ffn.gate.bias"), &tv = T(P + "ffn.gate.bias_vl");
    // element counts must match (1214 packs: bias F16 beside an F32 bias_vl; both are widened to fp32)
    auto elems = [](const DsTensor& t) { return t.bytes / (t.dtype == "F32" ? 4 : 2); };
    if (elems(tv) != elems(tb)) DIE("%sffn.gate.bias_vl: %s, %zu bytes; gate.bias %s, %zu", P.c_str(), tv.dtype.c_str(), tv.bytes, tb.dtype.c_str(), tb.bytes);
    y.gate_bvl = up_f32(P + "ffn.gate.bias_vl", al);
  }
  const Split ns = world > 1 ? NCOL : WHOLE, ks = world > 1 ? KROW : WHOLE;
  y.s_w1 = up_x3(P + "ffn.shared_experts.w1", ns, rank * Il, Il, al);
  y.s_w3 = up_x3(P + "ffn.shared_experts.w3", ns, rank * Il, Il, al);
  y.s_w2 = up_x3(P + "ffn.shared_experts.w2", ks, rank * Il, Il, al);
  y.e_w1 = up_x3(P + "ffn.experts", ns, rank * Il, Il, al, NE, P + "ffn.experts.%d.w1");
  y.e_w3 = up_x3(P + "ffn.experts", ns, rank * Il, Il, al, NE, P + "ffn.experts.%d.w3");
  y.e_w2 = up_x3(P + "ffn.experts", ks, rank * Il, Il, al, NE, P + "ffn.experts.%d.w2");
  if (y.engram) {
    y.g_wkv = up_x3(P + "engram.wkv", WHOLE, 0, 0, al);
    std::vector<void*> tmp;
    std::vector<float> qw(HC * D), kw(HC * D);
    const DsTensor& tq = T(P + "engram.q_weight");
    const DsTensor& tk = T(P + "engram.k_weight");
    // F32 (the 1017 pack) or BF16 (the release and the 1214 packs): widened exactly to fp32
    auto rd = [&](const DsTensor& t, std::vector<float>& v) {
      if (t.dtype == "F32" && t.bytes == v.size() * 4) return read(t, 0, v.size() * 4, v.data());
      if (t.dtype != "BF16" || t.bytes != v.size() * 2) DIE("Engram q/k weights: %s, expected F32 or BF16", t.dtype.c_str());
      std::vector<uint16_t> raw(v.size());
      read(t, 0, raw.size() * 2, raw.data());
      for (size_t i = 0; i < v.size(); i++) {
        const uint32_t u = (uint32_t)raw[i] << 16;
        memcpy(&v[i], &u, 4);
      }
    };
    rd(tq, qw);
    rd(tk, kw);
    for (size_t i = 0; i < qw.size(); i++) qw[i] *= kw[i];
    y.g_qk = dalloc<float>(qw.size());
    al.push_back(y.g_qk);
    CK(cudaMemcpy(y.g_qk, qw.data(), qw.size() * 4, cudaMemcpyHostToDevice));
  }
  y.loaded = true;
}

void DsModel::free_layer(int l) {
  DsLayer& y = L[l];
  CK(cudaStreamSynchronize(st));
  for (void* p : y.allocs) CK(cudaFree(p));
  y.allocs.clear();
  y.loaded = false;
}

// ---------------------------------------------------------------- tensor parallel
void DsModel::tp_init() {
  if (world == 1) return;
  const char* addr = getenv("DS_ADDR");
  const int port = env_int("DS_PORT", 29565);
  if (!addr) DIE("DS_ADDR (rank 0 fabric address) required");
  ncclUniqueId id;
  int one = 1;
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  inet_pton(AF_INET, addr, &a.sin_addr);
  if (rank == 0) {
    if (ncclGetUniqueId(&id) != ncclSuccess) DIE("ncclGetUniqueId");
    int ls = socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (bind(ls, (sockaddr*)&a, sizeof a) < 0 || listen(ls, 1) < 0) DIE("tp bind %s:%d", addr, port);
    fprintf(stderr, "ds: rank 0 waiting for rank 1 on %s:%d\n", addr, port);
    ctl = accept(ls, nullptr, nullptr);
    ::close(ls);
    if (ctl < 0) DIE("tp accept");
    xfer(ctl, &id, sizeof id, true);
  } else {
    for (int tries = 0;; tries++) {
      ctl = socket(AF_INET, SOCK_STREAM, 0);
      if (connect(ctl, (sockaddr*)&a, sizeof a) == 0) break;
      ::close(ctl);
      if (tries > 1200) DIE("tp connect %s:%d", addr, port);
      usleep(500000);
    }
    xfer(ctl, &id, sizeof id, false);
  }
  setsockopt(ctl, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  ncclComm_t comm;
  if (ncclResult_t e = ncclCommInitRank(&comm, world, id, rank); e != ncclSuccess)
    DIE("ncclCommInitRank: %s (%s)", ncclGetErrorString(e), ncclGetLastError(nullptr));
  nccl = comm;
  fprintf(stderr, "ds: rank %d/%d up\n", rank, world);
}
void DsModel::allreduce(float* p, size_t n) {
  if (world == 1 || !n) return;
  if (ncclResult_t e = ncclAllReduce(p, p, n, ncclFloat32, ncclSum, (ncclComm_t)nccl, st); e != ncclSuccess)
    DIE("ncclAllReduce(%zu floats): %s (%s)", n, ncclGetErrorString(e), ncclGetLastError((ncclComm_t)nccl));
}
void DsModel::ctl_send(int type, const std::vector<int>& payload) {
  int hdr[2] = {type, (int)payload.size()};
  xfer(ctl, hdr, sizeof hdr, true);
  if (!payload.empty()) xfer(ctl, (void*)payload.data(), payload.size() * 4, true);
}
void DsModel::quit() {
  if (world > 1 && rank == 0) ctl_send(CTL_QUIT, {});
}
// bench variants (ds_check DS_BENCH_VARIANTS; 1 Dec): setenv each NAME=VALUE of kv on both ranks, then bump
// ds_knob_epoch so the per-call knobs re-read. Load-time knobs (NCCL, KV, MAX_SLOTS, DS_GRAPH) are not affected.
static void apply_knobs(const std::string& kv) {
  size_t i = 0;
  while (i < kv.size()) {
    while (i < kv.size() && kv[i] == ' ') i++;
    size_t j = kv.find(' ', i);
    if (j == std::string::npos) j = kv.size();
    const std::string a = kv.substr(i, j - i);
    const size_t eq = a.find('=');
    if (eq != std::string::npos) setenv(a.substr(0, eq).c_str(), a.substr(eq + 1).c_str(), 1);
    i = j;
  }
  ds_knob_epoch++;
}
void DsModel::set_knobs(const std::string& kv) {
  CK(cudaStreamSynchronize(st));
  if (world > 1 && rank == 0) ctl_send(CTL_KNOB, std::vector<int>(kv.begin(), kv.end()));
  apply_knobs(kv);
}
void DsModel::follow() {
  if (rank == 0) DIE("follow() is for rank > 0");
  std::vector<int> b;
  StepHost h;
  for (;;) {
    int hdr[2];
    xfer(ctl, hdr, sizeof hdr, false);
    b.resize(hdr[1]);
    if (hdr[1]) xfer(ctl, b.data(), (size_t)hdr[1] * 4, false);
    if (hdr[0] == CTL_QUIT) return;
    if (hdr[0] == CTL_KNOB) {
      CK(cudaStreamSynchronize(st));
      apply_knobs(std::string(b.begin(), b.end()));
      continue;
    }
    if (hdr[0] == CTL_COPY_SLOT) {
      copy_slot(b[0], b[1]);
      continue;
    }
    if (hdr[0] == CTL_RESET_SLOT) {
      reset_slot(b[0]);
      continue;
    }
    if (hdr[0] == CTL_MTP) {  // [MTP]
      if (!mtp) DIE("rank %d: a draft pass but no drafter (DS_MTP=1 on every rank)", rank);
      mtp->draft_local(b);
      continue;
    }
    if (hdr[0] == CTL_COPY_PAGE) {
      copy_page(b[0], b[1]);
      continue;
    }
    if (hdr[0] == CTL_TIER_PUT || hdr[0] == CTL_TIER_GET || hdr[0] == CTL_TIER_DROP) {
      const uint64_t id = (uint64_t)(uint32_t)b[0] | (uint64_t)(uint32_t)b[1] << 32;
      if (hdr[0] == CTL_TIER_DROP) {
        tier_drop(id, b[2] == 0, false);  // b[2] == 0: the host copy only
        continue;
      }
      const int a = b[2], L = b[3], np = b[4];
      std::vector<int> pages(b.begin() + 5, b.begin() + 5 + np);
      if (hdr[0] == CTL_TIER_PUT) tier_put(id, a, pages, std::vector<int>(L, 0));  // only L matters here
      else tier_get(id, a, pages);  // a failure is agreed with rank 0 inside tier_get (item 30)
      continue;
    }
    const int* p = b.data();
    const int Mr = *p++, ns = *p++, nl = *p++;
    auto take = [&](std::vector<int>& v, int n) {
      v.assign(p, p + n);
      p += n;
    };
    take(h.tokens, Mr), take(h.row_seq, Mr), take(h.row_pos, Mr), take(h.seq_slot, ns), take(h.seq_row0, ns + 1);
    take(h.seq_ctx0, ns), take(h.seq_spec, ns), take(h.seq_npend, ns), take(h.logit_rows, nl), take(h.seq_pend, ns);
    for (int s = 0; s < ns; s++) {  // the step's page lists: rank 0's block table rows for these sequences
      const int npg = *p++;
      memcpy(&h_block_table[(size_t)h.seq_slot[s] * max_pages], p, (size_t)npg * 4);
      p += npg;
    }
    h.emb.clear();  // ds-vision: image rows from rank 0 (see forward)
    const int nruns = *p++;
    size_t nimg = 0;
    for (int i = 0; i < nruns; i++) nimg += p[2 * i + 1];
    emb_rx.resize(nimg * D);
    for (int i = 0, o = 0; i < nruns; i++) {
      const int row = *p++, n = *p++;
      xfer(ctl, emb_rx.data() + (size_t)o * D, (size_t)n * D * 2, false);
      h.emb.push_back({row, n, emb_rx.data() + (size_t)o * D});
      o += n;
    }
    forward_local(h);
  }
}
int DsModel::forward(const StepHost& h) {
  if (world > 1 && rank == 0) {
    std::vector<int> b{(int)h.tokens.size(), (int)h.seq_slot.size(), (int)h.logit_rows.size()};
    for (auto* v : {&h.tokens, &h.row_seq, &h.row_pos, &h.seq_slot, &h.seq_row0, &h.seq_ctx0, &h.seq_spec,
                    &h.seq_npend, &h.logit_rows})
      b.insert(b.end(), v->begin(), v->end());
    for (size_t s = 0; s < h.seq_slot.size(); s++) b.push_back(s < h.seq_pend.size() ? h.seq_pend[s] : 1);
    for (size_t s = 0; s < h.seq_slot.size(); s++) {  // pages covering each sequence's positions [0, send)
      const int send = h.seq_ctx0[s] + h.seq_row0[s + 1] - h.seq_row0[s], npg = std::min(max_pages, cdiv(send, PG));
      const int* bt = &h_block_table[(size_t)h.seq_slot[s] * max_pages];
      b.push_back(npg);
      b.insert(b.end(), bt, bt + npg);
    }
    // ds-vision: the step's image rows (runs of row, count), then their bf16 data right after the message. A step
    // without image rows sends one 0 here and nothing after it.
    b.push_back((int)h.emb.size());
    for (const EmbRun& e : h.emb) b.push_back(e.row), b.push_back(e.n);
    ctl_send(CTL_STEP, b);
    for (const EmbRun& e : h.emb) xfer(ctl, (void*)e.src, (size_t)e.n * D * 2, true);
  }
  // DS_STEPLOG=<file> (rank 0): one line per forward, "unix_time ms rows seqs", to line slow steps up with system logs
  static FILE* slog = getenv("DS_STEPLOG") && rank == 0 ? fopen(getenv("DS_STEPLOG"), "a") : nullptr;
  if (!slog) return forward_local(h);
  const double t0 = now_s();
  const int n = forward_local(h);
  CK(cudaStreamSynchronize(st));
  const double wall = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
  fprintf(slog, "%.3f %.2f %d %d\n", wall, 1e3 * (now_s() - t0), (int)h.tokens.size(), (int)h.seq_slot.size());
  fflush(slog);
  return n;
}
void DsModel::reset_slot(int slot) {
  if (world > 1 && rank == 0) ctl_send(CTL_RESET_SLOT, {slot});
  slot_len[slot] = 0;
  cone_release(slot);
  vblk[slot].on = false;  // [MTP]
}
void DsModel::cone_release(int slot) {
  ConeSlot& c = cslot[slot];
  if (c.tail >= 0) tail_owner[c.tail] = -1;
  c = ConeSlot{};
}
int DsModel::cone_after(int slot, int ctx0, int T, int pend) const {
  if (cone_mid < 0) return T;
  if (!pend) return T;  // 0 when a tail ring is free at the step (an upper bound either way)
  const ConeSlot& c = cslot[slot];
  if (!c.stale) return T;
  const int kc = std::min(T, cone_rows), avail = c.tail_end == ctx0 ? c.tail_n : 0;
  return kc + std::min(cone_rows - kc, avail);
}
void DsModel::copy_slot(int src, int dst) {
  if (world > 1 && rank == 0) ctl_send(CTL_COPY_SLOT, {src, dst});
  // a slot whose decoder rings lag its position (DS_CONE) must not be copied: the scheduler only snapshots at
  // seq_pend chunk ends (prompt end and snap_at points), where the decoder half ran
  if (cslot[src].stale) DIE("DS_CONE: copy of slot %d whose decoder state is stale (snapshot mid-prompt)", src);
  cone_release(dst);
  const int nst = max_slots + n_snap, len = slot_len[src];
  for (int l = 0; l < NL; l++)
    CK(cudaMemcpyAsync(ring + ((size_t)l * nst + dst) * RING * HD, ring + ((size_t)l * nst + src) * RING * HD,
                       (size_t)RING * HD * 2, cudaMemcpyDeviceToDevice, st));
  // compressed rows and index keys are paged: the scheduler shares full pages and copy_page()s the partial one
  for (int i = 0; i < 3; i++) {
    CK(cudaMemcpyAsync(pend_kv + ((size_t)i * nst + dst) * HD, pend_kv + ((size_t)i * nst + src) * HD, HD * 4,
                       cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(pend_sc + ((size_t)i * nst + dst) * HD, pend_sc + ((size_t)i * nst + src) * HD, HD * 4,
                       cudaMemcpyDeviceToDevice, st));
  }
  eng_hist[dst] = eng_hist[src];
  slot_len[dst] = len;
  spec_copy(src, dst);                   // [MTP] an unfolded verify block: its state at P
  if (mtp) mtp->copy_slot(src, dst);     // [MTP] drafter rings
}

void DsModel::copy_page(int src, int dst) {
  if (world > 1 && rank == 0) ctl_send(CTL_COPY_PAGE, {src, dst});
  if (src < 0 || dst < 0 || src >= n_pages || dst >= n_pages) DIE("copy_page %d -> %d out of range", src, dst);
  for (int i = 0; i < NSRC; i++) {
    CK(cudaMemcpyAsync(poolb(i) + (size_t)dst * rpp[i] * prow_b(), poolb(i) + (size_t)src * rpp[i] * prow_b(),
                       (size_t)rpp[i] * prow_b(), cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(ikey[i] + (size_t)dst * rpp[i] * ID, ikey[i] + (size_t)src * rpp[i] * ID,
                       (size_t)rpp[i] * ID * 2, cudaMemcpyDeviceToDevice, st));
  }
}

// ---------------------------------------------------------------- snapshot tier (host / disk)
namespace {
struct TierHdr {
  char magic[8];
  int32_t L, npages, rank, ntoks, pg;
  uint64_t id, page_bytes, blob_bytes;
};
}  // namespace
std::string DsModel::tier_path(uint64_t id) const {
  char b[64];
  snprintf(b, sizeof b, "/%016llx.r%d.dstier", (unsigned long long)id, rank);
  return tier_dir + b;
}
void DsModel::tier_walk(int slot, const std::vector<int>& pages, bool save,
                        const std::function<void(void*, size_t)>& dev, const std::function<void(void*, size_t)>& hostseg) {
  const int nst = max_slots + n_snap;
  for (int l = 0; l < NL; l++) dev(ring + ((size_t)l * nst + slot) * RING * HD, (size_t)RING * HD * 2);
  for (int i = 0; i < 3; i++) dev(pend_kv + ((size_t)i * nst + slot) * HD, HD * 4);
  for (int i = 0; i < 3; i++) dev(pend_sc + ((size_t)i * nst + slot) * HD, HD * 4);
  int meta[5] = {0, 0, 0, 0, 0};
  if (save) {
    meta[0] = (int)eng_hist[slot].size();
    for (int i = 0; i < meta[0]; i++) meta[1 + i] = eng_hist[slot][i];
    meta[4] = slot_len[slot];
  }
  hostseg(meta, sizeof meta);
  if (!save) {
    eng_hist[slot].assign(meta + 1, meta + 1 + meta[0]);
    slot_len[slot] = meta[4];
    cone_release(slot);
  }
  for (int pg : pages)
    for (int i = 0; i < NSRC; i++) {
      dev(poolb(i) + (size_t)pg * rpp[i] * prow_b(), (size_t)rpp[i] * prow_b());
      dev(ikey[i] + (size_t)pg * rpp[i] * ID, (size_t)rpp[i] * ID * 2);
    }
}
// Copy a slot's state + pages to (save) or from a host blob. Layout: rings [NL][RING][HD] bf16, pending kv / gate
// [3][HD] f32 each, Engram history (count + 3) and length, then per page every source's pool rows and index keys.
void DsModel::tier_state(int slot, const std::vector<int>& pages, uint8_t* buf, bool save) {
  size_t o = 0;
  tier_walk(slot, pages, save,
            [&](void* d, size_t n) {
              if (save) CK(cudaMemcpyAsync(buf + o, d, n, cudaMemcpyDeviceToHost, st));
              else CK(cudaMemcpyAsync(d, buf + o, n, cudaMemcpyHostToDevice, st));
              o += n;
            },
            [&](void* h, size_t n) {
              if (save) memcpy(buf + o, h, n);
              else memcpy(h, buf + o, n);
              o += n;
            });
  CK(cudaStreamSynchronize(st));
}
static bool write_all(int fd, const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*)p;
  while (n) {
    ssize_t k = write(fd, b, n);
    if (k <= 0) return false;
    b += k, n -= (size_t)k;
  }
  return true;
}
static bool read_all(int fd, void* p, size_t n) {
  uint8_t* b = (uint8_t*)p;
  while (n) {
    ssize_t k = read(fd, b, n);
    if (k <= 0) return false;
    b += k, n -= (size_t)k;
  }
  return true;
}
// Streamed disk write: header, token ids (rank 0), then the blob through the staging buffer. Every full chunk is
// written, forced to disk (sync_file_range) and dropped from the page cache, so the extra host memory is one chunk of
// staging plus at most one chunk of dirty pages, whatever the snapshot's size.
bool DsModel::tier_write_stream(const std::string& tmp, const void* hdr, size_t hdr_n, const std::vector<int>& toks,
                                int slot, const std::vector<int>& pages) {
  if (tier_stage.size() != tier_chunk) tier_stage.assign(tier_chunk, 0);
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) return false;
  bool ok = write_all(fd, hdr, hdr_n) && (toks.empty() || write_all(fd, toks.data(), toks.size() * 4));
  off_t done = 0;  // bytes forced to disk and dropped
  off_t pos = (off_t)::lseek(fd, 0, SEEK_CUR);
  size_t fill = 0;
  auto flush = [&]() {
    if (!ok || !fill) return;
    CK(cudaStreamSynchronize(st));
    ok = write_all(fd, tier_stage.data(), fill);
    pos += (off_t)fill, fill = 0;
    if (ok) {
      sync_file_range(fd, done, pos - done, SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
      posix_fadvise(fd, done, pos - done, POSIX_FADV_DONTNEED);
      done = pos;
    }
  };
  tier_walk(slot, pages, true,
            [&](void* d, size_t n) {
              uint8_t* p = (uint8_t*)d;
              while (n && ok) {
                const size_t k = std::min(n, tier_chunk - fill);
                CK(cudaMemcpyAsync(tier_stage.data() + fill, p, k, cudaMemcpyDeviceToHost, st));
                fill += k, p += k, n -= k;
                if (fill == tier_chunk) flush();
              }
            },
            [&](void* h, size_t n) {
              uint8_t* p = (uint8_t*)h;
              while (n && ok) {
                CK(cudaStreamSynchronize(st));  // the staging bytes before it must have landed (in order anyway)
                const size_t k = std::min(n, tier_chunk - fill);
                memcpy(tier_stage.data() + fill, p, k);
                fill += k, p += k, n -= k;
                if (fill == tier_chunk) flush();
              }
            });
  flush();
  if (ok) ok = fdatasync(fd) == 0;
  posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  return ::close(fd) == 0 && ok;
}
// Streamed disk read into slot / pages, the inverse: the blob is read a chunk at a time into the staging buffer.
bool DsModel::tier_read_stream(const std::string& path, int slot, const std::vector<int>& pages) {
  if (tier_stage.size() != tier_chunk) tier_stage.assign(tier_chunk, 0);
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return false;
  TierHdr hd{};
  bool ok = read_all(fd, &hd, sizeof hd) && ::lseek(fd, (off_t)hd.ntoks * 4, SEEK_CUR) >= 0;
  posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
  size_t have = 0, at = 0;  // bytes in the stage, bytes of it consumed
  auto refill = [&]() {
    CK(cudaStreamSynchronize(st));  // the stage's previous bytes have been copied to the GPU
    const off_t p0 = ::lseek(fd, 0, SEEK_CUR);
    ssize_t k = ::read(fd, tier_stage.data(), tier_chunk);
    if (k <= 0) { ok = false; return; }
    posix_fadvise(fd, p0, k, POSIX_FADV_DONTNEED);
    have = (size_t)k, at = 0;
  };
  tier_walk(slot, pages, false,
            [&](void* d, size_t n) {
              uint8_t* p = (uint8_t*)d;
              while (n && ok) {
                if (at == have) refill();
                if (!ok) break;
                const size_t k = std::min(n, have - at);
                CK(cudaMemcpyAsync(p, tier_stage.data() + at, k, cudaMemcpyHostToDevice, st));
                at += k, p += k, n -= k;
              }
            },
            [&](void* h, size_t n) {
              uint8_t* p = (uint8_t*)h;
              while (n && ok) {
                if (at == have) refill();
                if (!ok) break;
                const size_t k = std::min(n, have - at);
                memcpy(p, tier_stage.data() + at, k);
                at += k, p += k, n -= k;
              }
            });
  CK(cudaStreamSynchronize(st));
  posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
  ::close(fd);
  return ok;
}
static size_t tier_blob_bytes(size_t page_bytes, int npages) {
  return (size_t)NL * RING * HD * 2 + (size_t)6 * HD * 4 + 5 * 4 + (size_t)npages * page_bytes;
}
// DS_SNAP_DIR / HOST_SNAP_GB / DISK_SNAP_GB / TIER_MIN; the disk index is read at start, and with two ranks only ids
// present on both are kept (rank 1 sends its list; rank 0 answers with the kept list; each deletes the rest)
void DsModel::tier_init() {
  tier_host_cap = (size_t)env_int("HOST_SNAP_GB", 0) << 30;
  tier_disk_cap = (size_t)env_int("DISK_SNAP_GB", 200) << 30;
  tier_min = env_int("TIER_MIN", 4096);
  tier_dir = getenv("DS_SNAP_DIR") ? getenv("DS_SNAP_DIR") : "";
  tier_pol = tier_ttl::policy_from_env();
  tier_ttl::ForeignSweep foreign;
  const double t_start = tier_ttl::now();
  if (!tier_dir.empty()) {
    mkdir(tier_dir.c_str(), 0700);
    std::vector<std::pair<double, uint64_t>> order;
    std::set<std::string> bad;  // this rank's files that fail the layout check (another build's or configuration's)
    if (DIR* d = opendir(tier_dir.c_str())) {
      const std::string suf = ".r" + std::to_string(rank) + ".dstier";
      while (dirent* e = readdir(d)) {
        const std::string f = e->d_name;
        if (f.size() < suf.size() || f.compare(f.size() - suf.size(), suf.size(), suf)) continue;
        const std::string path = tier_dir + "/" + f;
        FILE* fp = fopen(path.c_str(), "rb");
        TierHdr hd{};
        bool ok = fp && fread(&hd, sizeof hd, 1, fp) == 1 && !memcmp(hd.magic, "DSTIER01", 8) && hd.rank == rank &&
                  hd.pg == PG && hd.page_bytes == page_bytes && hd.blob_bytes == tier_blob_bytes(page_bytes, hd.npages);
        TierEnt en;
        if (ok && hd.ntoks) {
          en.toks.resize(hd.ntoks);
          ok = fread(en.toks.data(), 4, hd.ntoks, fp) == (size_t)hd.ntoks;
        }
        struct stat sb;
        if (fp) fstat(fileno(fp), &sb), fclose(fp);
        if (!ok || (rank == 0 && hd.ntoks != hd.L)) {
          fprintf(stderr, "ds: tier: ignoring %s (layout differs)\n", path.c_str());
          bad.insert(f);
          continue;
        }
        en.L = hd.L, en.npages = hd.npages, en.bytes = hd.blob_bytes, en.disk = true;
        const double mt = (double)sb.st_mtim.tv_sec + 1e-9 * sb.st_mtim.tv_nsec;
        en.last = mt;  // its last use (a hit touches the file)
        tier[hd.id] = std::move(en);
        tier_disk_used += hd.blob_bytes;
        order.push_back({mt, hd.id});
      }
      closedir(d);
    }
    std::sort(order.begin(), order.end());
    for (auto& [t, id] : order) tier[id].used = ++tier_clock;
    // SNAP_FOREIGN_DAYS (0.8.3): this rank's unreadable files and its leftover .tmp files, once idle for that long
    foreign = tier_ttl::sweep_foreign(tier_dir, tier_pol, t_start,
                                      [&](const std::string& f) { return tier_ttl::ds_foreign(f, rank, bad); });
    tier_expire(t_start, "at start", false);  // each rank on its own clock; the agreement below settles any difference
  }
  if (world > 1) {  // keep only entries both ranks hold
    std::vector<uint64_t> ids;
    if (rank == 1) {
      for (auto& [id, e] : tier) ids.push_back(id);
      int n = (int)ids.size();
      xfer(ctl, &n, 4, true);
      if (n) xfer(ctl, ids.data(), (size_t)n * 8, true);
      xfer(ctl, &n, 4, false);
      ids.resize(n);
      if (n) xfer(ctl, ids.data(), (size_t)n * 8, false);
    } else {
      int n = 0;
      xfer(ctl, &n, 4, false);
      std::vector<uint64_t> other(n);
      if (n) xfer(ctl, other.data(), (size_t)n * 8, false);
      std::sort(other.begin(), other.end());
      for (auto& [id, e] : tier)
        if (std::binary_search(other.begin(), other.end(), id)) ids.push_back(id);
      n = (int)ids.size();
      xfer(ctl, &n, 4, true);
      if (n) xfer(ctl, ids.data(), (size_t)n * 8, true);
    }
    std::sort(ids.begin(), ids.end());
    for (auto it = tier.begin(); it != tier.end();)
      if (!std::binary_search(ids.begin(), ids.end(), it->first)) {
        tier_disk_used -= it->second.bytes;
        const uint64_t id = it->first;
        it = tier.erase(it);
        unlink(tier_path(id).c_str());
      } else ++it;
  }
  if (tier_on())
    fprintf(stderr, "ds: snapshot tier: host %.1f GiB, disk %s (cap %.0f GiB), %zu entries on disk (%.2f GiB), min %d; "
                    "%zu unreadable / leftover files left alone (%.2f GiB), %zu removed (%.2f GiB, idle over "
                    "SNAP_FOREIGN_DAYS); %s\n",
            tier_host_cap / 1073741824.0, tier_dir.empty() ? "off" : tier_dir.c_str(), tier_disk_cap / 1073741824.0,
            tier.size(), tier_disk_used / 1073741824.0, tier_min, foreign.kept, foreign.kept_bytes / 1073741824.0,
            foreign.removed, foreign.removed_bytes / 1073741824.0, tier_pol.describe().c_str());
}
void DsModel::tier_drop(uint64_t id, bool host_only, bool mirror) {
  auto it = tier.find(id);
  if (it == tier.end()) return;
  if (mirror && world > 1 && rank == 0) ctl_send(CTL_TIER_DROP, {(int)(uint32_t)id, (int)(uint32_t)(id >> 32), host_only ? 0 : 1});
  if (!it->second.host.empty()) tier_host_used -= it->second.bytes;
  std::vector<uint8_t>().swap(it->second.host);
  if (host_only && it->second.disk) return;
  const bool disk = it->second.disk;
  if (disk) tier_disk_used -= it->second.bytes;  // the accounting first, then the file
  tier.erase(it);
  if (disk) unlink(tier_path(id).c_str());
}
void DsModel::tier_used(uint64_t id, TierEnt& e) {
  e.used = ++tier_clock;
  e.last = tier_ttl::now();
  if (e.disk) tier_ttl::touch(tier_path(id), e.last);
}
size_t DsModel::tier_expire(double t, const char* when, bool mirror) {
  size_t freed = 0;
  const size_t n = tier_ttl::expire(
      tier, tier_pol, t, [&](uint64_t, const TierEnt& e) { return std::make_pair(tier_pol.pinned_len(e.L), e.last); },
      [](const TierEnt& e) { return e.bytes; }, [&](uint64_t id) { tier_drop(id, false, mirror); }, &freed);
  if (n) {
    tier_expired += (long)n, tier_expired_bytes += freed;
    fprintf(stderr, "ds: rank %d: tier: %zu entries expired %s (%.2f GiB; %s); %zu left (%.2f GiB on disk)\n", rank, n,
            when, freed / 1073741824.0, tier_pol.describe().c_str(), tier.size(), tier_disk_used / 1073741824.0);
  }
  return n;
}
void DsModel::tier_tick() {  // rank 0 decides (as in tier_trim) and mirrors each drop
  if (rank != 0 || !tier_on() || tier.empty()) return;
  const double t = tier_ttl::now();
  if (tier_sw.due(tier_pol, t)) tier_expire(t, "(timer)", true);
}
// rank 0 decides what leaves (least recently used first) and mirrors each drop, so both ranks hold the same entries
void DsModel::tier_trim() {
  if (rank != 0) return;
  auto lru = [&](bool host) {
    auto v = tier.end();
    for (auto it = tier.begin(); it != tier.end(); ++it)
      if ((host ? !it->second.host.empty() : it->second.disk) && (v == tier.end() || it->second.used < v->second.used))
        v = it;
    return v;
  };
  auto drop = [&](std::map<uint64_t, TierEnt>::iterator it, bool host_only) { tier_drop(it->first, host_only, true); };
  for (auto v = lru(true); tier_host_used > tier_host_cap && v != tier.end(); v = lru(true)) drop(v, true);
  for (auto v = lru(false); !tier_dir.empty() && tier_disk_used > tier_disk_cap && v != tier.end(); v = lru(false))
    drop(v, false);
}
void DsModel::tier_put(uint64_t id, int sslot, const std::vector<int>& pages, const std::vector<int>& toks) {
  const int L = (int)toks.size();
  if (world > 1 && rank == 0) {
    std::vector<int> b{(int)(uint32_t)id, (int)(uint32_t)(id >> 32), sslot, L, (int)pages.size()};
    b.insert(b.end(), pages.begin(), pages.end());
    ctl_send(CTL_TIER_PUT, b);
  }
  auto it = tier.find(id);
  if (it != tier.end()) {
    tier_used(id, it->second);
    return;
  }
  if (cslot[sslot].stale) DIE("tier: snapshot slot %d is stale", sslot);
  const double t0 = now_s();
  TierEnt e;
  e.L = L, e.npages = (int)pages.size(), e.bytes = tier_blob_bytes(page_bytes, e.npages), e.used = ++tier_clock;
  e.last = tier_ttl::now();
  if (rank == 0) e.toks = toks;
  if (tier_stream && !tier_dir.empty() && !tier_host_cap) {  // disk only: stream, no whole-snapshot host buffer
    const std::string path = tier_path(id), tmp = path + ".tmp";
    TierHdr hd{};
    memcpy(hd.magic, "DSTIER01", 8);
    hd.L = L, hd.npages = e.npages, hd.rank = rank, hd.ntoks = rank == 0 ? L : 0, hd.pg = PG;
    hd.id = id, hd.page_bytes = page_bytes, hd.blob_bytes = e.bytes;
    const bool ok = tier_write_stream(tmp, &hd, sizeof hd, rank == 0 ? toks : std::vector<int>(), sslot, pages);
    if (ok && rename(tmp.c_str(), path.c_str()) == 0) e.disk = true, tier_disk_used += e.bytes, tier_ttl::touch(path, e.last);
    else unlink(tmp.c_str()), fprintf(stderr, "ds: tier: rank %d could not write %s\n", rank, path.c_str());
    if (!e.disk) return;
    tier[id] = std::move(e);
    tier_puts++;
    if (rank == 0)
      fprintf(stderr, "ds: tier put %016llx: %d tokens, %d pages, %.0f MiB, streamed (%zu MiB chunks) %.0f ms\n",
              (unsigned long long)id, L, (int)pages.size(), tier[id].bytes / 1048576.0, tier_chunk >> 20, 1e3 * (now_s() - t0));
    tier_trim();
    return;
  }
  std::vector<uint8_t> buf(e.bytes);
  tier_state(sslot, pages, buf.data(), true);
  const double t1 = now_s();
  if (!tier_dir.empty()) {
    const std::string path = tier_path(id), tmp = path + ".tmp";
    FILE* fp = fopen(tmp.c_str(), "wb");
    TierHdr hd{};
    memcpy(hd.magic, "DSTIER01", 8);
    hd.L = L, hd.npages = e.npages, hd.rank = rank, hd.ntoks = rank == 0 ? L : 0, hd.pg = PG;
    hd.id = id, hd.page_bytes = page_bytes, hd.blob_bytes = e.bytes;
    bool ok = fp && fwrite(&hd, sizeof hd, 1, fp) == 1 && (!hd.ntoks || fwrite(toks.data(), 4, L, fp) == (size_t)L) &&
              fwrite(buf.data(), 1, buf.size(), fp) == buf.size() && fflush(fp) == 0 && fdatasync(fileno(fp)) == 0;
    if (fp) posix_fadvise(fileno(fp), 0, 0, POSIX_FADV_DONTNEED), fclose(fp);
    if (ok && rename(tmp.c_str(), path.c_str()) == 0) e.disk = true, tier_disk_used += e.bytes, tier_ttl::touch(path, e.last);
    else unlink(tmp.c_str()), fprintf(stderr, "ds: tier: rank %d could not write %s\n", rank, path.c_str());
  }
  if (tier_host_cap) e.host = std::move(buf), tier_host_used += e.bytes;
  if (e.host.empty() && !e.disk) return;
  tier[id] = std::move(e);
  tier_puts++;
  if (rank == 0)
    fprintf(stderr, "ds: tier put %016llx: %d tokens, %d pages, %.0f MiB, save %.0f ms, disk %.0f ms\n",
            (unsigned long long)id, L, (int)pages.size(), tier[id].bytes / 1048576.0, 1e3 * (t1 - t0), 1e3 * (now_s() - t1));
  tier_trim();
}
bool DsModel::tier_get(uint64_t id, int slot, const std::vector<int>& pages) {
  vblk[slot].on = false;  // [MTP] the slot's state is replaced: an unfolded verify block no longer applies (rehearsal 1 Dec)
  auto it = tier.find(id);
  if (rank == 0 && it == tier.end()) return false;
  if (world > 1 && rank == 0) {
    std::vector<int> b{(int)(uint32_t)id, (int)(uint32_t)(id >> 32), slot, it->second.L, (int)pages.size()};
    b.insert(b.end(), pages.begin(), pages.end());
    ctl_send(CTL_TIER_GET, b);
  }
  // 0.8.0 (item 30): an entry that cannot be restored on a rank (no entry, a file deleted or truncated under the running
  // server, a disk error, a page count that does not match) is a cache miss, never a DIE. With TP = 2 both ranks read and
  // then agree (one all-reduce of a failure flag), so a one-rank failure is a miss on both: both drop the entry, rank 0
  // returns false and the scheduler resets the slot (mirrored to rank 1) and prefills the prompt normally.
  const double t0 = now_s();
  bool from_disk = false, ok = it != tier.end();
  const char* why = ok ? "" : "no entry on this rank";
  if (ok && (int)pages.size() != it->second.npages) ok = false, why = "page count does not match the entry";
  if (ok) {
    TierEnt& e = it->second;
    if (!e.host.empty()) {
      tier_state(slot, pages, e.host.data(), false);
    } else if (tier_stream) {
      errno = 0;
      if (!tier_read_stream(tier_path(id), slot, pages)) ok = false, why = errno ? strerror(errno) : "short read";
      from_disk = true;
    } else {
      std::vector<uint8_t> buf(e.bytes);
      errno = 0;
      FILE* fp = fopen(tier_path(id).c_str(), "rb");
      TierHdr hd{};
      ok = fp && fread(&hd, sizeof hd, 1, fp) == 1 && fseek(fp, (long)hd.ntoks * 4, SEEK_CUR) == 0 &&
           fread(buf.data(), 1, buf.size(), fp) == buf.size();
      if (!ok) why = errno ? strerror(errno) : "short read";
      if (fp) posix_fadvise(fileno(fp), 0, 0, POSIX_FADV_DONTNEED), fclose(fp);
      if (ok) tier_state(slot, pages, buf.data(), false);
      from_disk = true;
    }
  }
  bool all_ok = ok;
  if (world > 1) {  // both ranks reach here for every CTL_TIER_GET, in the same order as every other collective
    if (!tier_flag_d) CK(cudaMalloc(&tier_flag_d, sizeof(float)));
    float f = ok ? 0.f : 1.f;
    CK(cudaMemcpyAsync(tier_flag_d, &f, sizeof f, cudaMemcpyHostToDevice, st));
    allreduce(tier_flag_d, 1);
    CK(cudaMemcpyAsync(&f, tier_flag_d, sizeof f, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    all_ok = f == 0.f;
  }
  if (!all_ok) {
    fprintf(stderr, "ds: rank %d: tier get %016llx: %s (%s); entry dropped, the prompt is prefilled instead\n", rank,
            (unsigned long long)id, ok ? "the other rank could not restore it" : why, tier_path(id).c_str());
    if (it != tier.end()) tier_drop(id, false, false);  // both ranks reach this together: no mirror
    tier_misses++;
    return false;
  }
  TierEnt& e = it->second;
  if (from_disk) tier_disk_gets++;
  tier_used(id, e);
  tier_gets++;
  if (rank == 0)
    fprintf(stderr, "ds: tier get %016llx: %d tokens into slot %d from %s, %.0f ms\n", (unsigned long long)id, e.L, slot,
            from_disk ? "disk" : "host", 1e3 * (now_s() - t0));
  return true;
}

// ---------------------------------------------------------------- step
void DsModel::set_step(const StepHost& h) {
  M = (int)h.tokens.size();
  S = (int)h.seq_slot.size();
  NLG = (int)h.logit_rows.size();
  if (M > max_rows || NLG > max_logits) DIE("step too large: %d rows, %d logits", M, NLG);
  hrpos = h.row_pos, hrseq = h.row_seq, hsrow0 = h.seq_row0, hsctx0 = h.seq_ctx0, hsslot = h.seq_slot, hlrows = h.logit_rows;
  std::vector<int> send(S), lat2;
  max_send = 0;
  for (int s = 0; s < S; s++) {
    send[s] = h.seq_ctx0[s] + h.seq_row0[s + 1] - h.seq_row0[s];
    max_send = std::max(max_send, send[s]);
    if (send[s] > max_ctx) DIE("sequence beyond MAX_CTX (%d > %d)", send[s], max_ctx);
    if (h.seq_slot[s] >= max_slots + n_snap) DIE("slot %d out of range", h.seq_slot[s]);
    slot_len[h.seq_slot[s]] = send[s];
  }
  spec_step(h);  // [MTP] verify blocks: fold earlier ones, record this step's (slot_len of a block = its ctx0)
  for (int r = 0; r < M; r++)
    if (h.row_pos[r] % 2) lat2.push_back(r);
  n_lat2 = (int)lat2.size();
  int* p = h_tab;
  int* dp = d_tab;
  auto put = [&](int*& dst, const std::vector<int>& v, int n) {
    dst = dp;
    memcpy(p, v.data(), v.size() * 4);
    p += n, dp += n;
  };
  img_step = false;
  for (int t : h.tokens) img_step |= t >= VOC;
  if (img_step) {  // ds-vision: image rows read embedding row 0 (overwritten by their own rows after ds_embed)
    if (h.emb.empty()) DIE("image rows without embeddings");
    tok_clean.assign(h.tokens.begin(), h.tokens.end());
    std::vector<int> f(M, 0);
    for (int r = 0; r < M; r++)
      if (tok_clean[r] >= VOC) tok_clean[r] = 0, f[r] = 1;
    imgf0 = f;
    img_flags(0, f);
  }
  put(d_tok, img_step ? tok_clean : h.tokens, rows_cap);
  put(d_rpos, h.row_pos, rows_cap);
  put(d_rseq, h.row_seq, rows_cap);
  put(d_lat2, lat2, rows_cap);
  put(d_sslot, h.seq_slot, max_slots + 2);
  put(d_srow0, h.seq_row0, max_slots + 2);
  put(d_sctx0, h.seq_ctx0, max_slots + 2);
  put(d_send, send, max_slots + 2);
  put(d_lrows, h.logit_rows, max_logits);
  // page lists: sequence s's pages for positions [0, send) at spt[s] (the block table row of its slot)
  std::vector<int> spt(S), pt;
  for (int s = 0; s < S; s++) {
    const int npg = cdiv(send[s], PG);
    const int* bt = &h_block_table[(size_t)h.seq_slot[s] * max_pages];
    spt[s] = (int)pt.size();
    for (int i = 0; i < npg; i++) {
      if (bt[i] < 0 || bt[i] >= n_pages) DIE("slot %d: page %d of position %d out of range", h.seq_slot[s], bt[i], i * PG);
      pt.push_back(bt[i]);
    }
  }
  put(d_spt, spt, max_slots + 2);
  if ((size_t)(p - h_tab) + pt.size() > tab_ints) DIE("step page lists too large");
  put(d_pt, pt, (int)pt.size());
  CK(cudaMemcpyAsync(d_tab, h_tab, (size_t)(p - h_tab) * 4, cudaMemcpyHostToDevice, st));
}

// Hash every row's n-grams for both Engram layers and copy the table rows (values + scales) into pinned memory.
void DsModel::engram_gather(const StepHost& h) {
  const size_t rb = (size_t)ENG_COLS * (ENG_DIM + 8);
  static const int pool_n = env_int("DS_ENGRAM_POOL", 64);  // 0: the serial path (byte-identical, 28 Nov gate)
  if (pool_n > 0 && !eng_pool) eng_pool = new EngPool(pool_n);
  if (eng_pool)
    for (auto& b : eng_batch) eng_pool->wait(&b);  // a step that stopped before layer 14 (DS_LAYERS) left one queued
  for (auto& b : eng_batch) b.v.clear();
  for (int s = 0; s < S; s++) {
    const int slot = h.seq_slot[s], r0 = h.seq_row0[s], r1 = h.seq_row0[s + 1], ctx0 = h.seq_ctx0[s];
    std::vector<int>& hist = eng_hist[slot];  // compressed ids at ctx0-1, ctx0-2, ctx0-3 (as many as exist)
    // ds-vision: an image-span row (id >= VOC) is a dead source (-1, also in the 3-position history): it blocks its
    // shift and every higher one, as a position before 0 does (mlx_vlm 0.7.8 NgramHashState.DEAD)
    auto cid_at = [&](int pos) -> int {  // compressed id at absolute position pos (pos >= max(0, ctx0 - 3))
      if (pos >= ctx0) {
        const int t = h.tokens[r0 + pos - ctx0];
        return t >= VOC ? -1 : tmap[t];
      }
      return hist[ctx0 - 1 - pos];
    };
    for (int r = r0; r < r1; r++) {
      const int pos = ctx0 + r - r0;
      int64_t tok[4];
      bool blocked = false;
      for (int k = 0; k < 4; k++) {
        blocked = blocked || pos < k;
        const int c = blocked ? 0 : cid_at(pos - k);
        blocked = blocked || c < 0;
        tok[k] = blocked ? pad_cid : c;
      }
      for (int li = 0; li < 2; li++) {
        uint8_t* out = h_erows + ((size_t)li * max_rows + r) * rb;
        int64_t rolling = tok[0] * mult[li][0];
        for (int gi = 1; gi < 4; gi++) {
          rolling ^= tok[gi] * mult[li][gi];
          for (int hh = 0; hh < 8; hh++) {
            const int64_t id = rolling % prime[li][gi - 1][hh] + eoff[li][(gi - 1) * 8 + hh];
            const int c = (gi - 1) * 8 + hh;
            if (eng_pool) {
              if (eng_ship() && rank > 0) continue;  // DS_ENG_SHIP: rank 0 sends these rows
              eng_batch[li].v.push_back({out + (size_t)c * (ENG_DIM + 8), etab[li].w + id * ENG_DIM, etab[li].s + id * 8});
              continue;
            }
            memcpy(out + (size_t)c * (ENG_DIM + 8), etab[li].w + id * ENG_DIM, ENG_DIM);
            memcpy(out + (size_t)c * (ENG_DIM + 8) + ENG_DIM, etab[li].s + id * 8, 8);
          }
        }
      }
    }
    // new history: the last 3 positions before send
    std::vector<int> nh;
    const int send = ctx0 + r1 - r0;
    for (int pos = send - 1; pos >= std::max(0, send - 3); pos--) nh.push_back(cid_at(pos));
    hist = nh;
  }
  if (eng_pool) {  // both layers' reads go out now; each layer's upload waits for its batch (engram_upload)
    eng_t_submit = now_s();
    eng_pool->submit(&eng_batch[0]);
    eng_pool->submit(&eng_batch[1]);
    return;
  }
  for (int li = 0; li < 2; li++)
    CK(cudaMemcpyAsync(d_erows + (size_t)li * max_rows * rb, h_erows + (size_t)li * max_rows * rb, (size_t)M * rb,
                       cudaMemcpyHostToDevice, st));
}

// Pool mode: the host rows of Engram layer li are complete -> upload them (on st, ahead of the layer's dequant). Layer
// 14's reads land while layers 0-13 are enqueued and run.
// DS_ENG_SHIP (default 1 since 1 Dec; 0 = each rank reads its own; two ranks, Engram pool): only rank 0 reads the Engram rows; it sends each layer's rows to rank 1 as
// soon as they are complete (~12.7 KB a layer at one row). Rank 1 then reads nothing from its own disk: its reads
// started later (it learns the step over TCP) and stalled its layer 1, and rank 0 waited for it in the all-reduce.
bool DsModel::eng_ship() const {
  static const bool on = env_int("DS_ENG_SHIP", 1) != 0;
  return on && world > 1 && eng_pool != nullptr;
}
void DsModel::engram_upload(int li) {
  if (!eng_pool || eng_ready) return;
  const size_t rb = (size_t)ENG_COLS * (ENG_DIM + 8);
  // DS_ENG_TIMING=1 (rank 0): host time blocked here per layer, and when the rows were complete after submission
  static const bool timing = env_int("DS_ENG_TIMING", 0) && rank == 0;
  const double t0 = timing ? now_s() : 0;
  eng_pool->wait(&eng_batch[li]);
  if (eng_ship()) {  // DS_ENG_SHIP: rank 0's rows go to rank 1 over the control socket (the same bytes)
    uint8_t* rows = h_erows + (size_t)li * max_rows * rb;
    int hdr[2] = {CTL_ENG_ROWS, (int)((size_t)M * rb / 4)};
    if (rank == 0) {
      xfer(ctl, hdr, sizeof hdr, true);
      xfer(ctl, rows, (size_t)M * rb, true);
    } else {
      int got[2];
      xfer(ctl, got, sizeof got, false);
      if (got[0] != CTL_ENG_ROWS || got[1] != hdr[1]) DIE("DS_ENG_SHIP: expected %d Engram words, got type %d / %d", hdr[1], got[0], got[1]);
      xfer(ctl, rows, (size_t)M * rb, false);
    }
  }
  if (timing) {
    static double blocked[2], ready[2];
    static long n[2];
    const double t1 = now_s();
    blocked[li] += t1 - t0, ready[li] += t1 - eng_t_submit, n[li]++;
    if (li == 1 && n[1] % 64 == 0)
      fprintf(stderr, "ds: Engram (%d steps, %zu rows a layer): layer 1 blocked %.3f ms, ready %.3f ms after submit; "
              "layer 14 blocked %.3f, ready %.3f\n", (int)n[1], eng_batch[0].v.size(), 1e3 * blocked[0] / n[0],
              1e3 * ready[0] / n[0], 1e3 * blocked[1] / n[1], 1e3 * ready[1] / n[1]);
  }
  CK(cudaMemcpyAsync(d_erows + (size_t)li * max_rows * rb, h_erows + (size_t)li * max_rows * rb, (size_t)M * rb,
                     cudaMemcpyHostToDevice, st));
}

void DsModel::lin(const void* xin, bool xf32, int ldx, int rows, const X3W& w, void* out, bool of32, int ldo, bool acc) {
  x3_linear(xin, xf32, ldx, rows, w, out, of32, ldo, acc, xs, st);
}

// DS_CONE at the midpoint: the step's rows from here on are, per sequence, nt tail rows (this slot's saved midpoint
// inputs of the positions just before the chunk) and the chunk's last kc rows. Gathers their streams (hs) and pre-mix
// (mixF) into rows 0..M-1, saves skipped chunks' rows to their tail rings, and switches the row tables. Positions of a
// sequence stay contiguous: its kept rows start at ctx0' = end - kc - nt (earlier positions come from the rings).
int DsModel::cone_compact(const StepHost& h, const std::vector<int>& kc, const std::vector<int>& nt, float* mixF) {
  const size_t sb = (size_t)HC * D * 2, mb = (size_t)NMIX * 4;  // bytes per row: streams, pre-mix
  uint8_t* tmp_s = reinterpret_cast<uint8_t*>(ye);                // P * D fp32 >= rows_cap * 4D bf16
  uint8_t* tmp_m = reinterpret_cast<uint8_t*>(part2);
  if ((size_t)rows_cap * sb > (size_t)rows_cap * TOPK * D * 4 || (size_t)rows_cap * mb > part2_elems * 4)
    DIE("DS_CONE: gather scratch");
  std::vector<int> rpos, rseq, row0(S + 1, 0), ctx0(S), lrows;
  auto cp = [&](void* d, const void* s_, size_t n) { CK(cudaMemcpyAsync(d, s_, n, cudaMemcpyDeviceToDevice, st)); };
  // ring <-> rows: positions [p0, p0 + n) of ring t (at most two contiguous pieces)
  auto ringcp = [&](int t, int p0, int n, uint8_t* rows_s, uint8_t* rows_m, bool to_ring) {
    uint8_t* rs = reinterpret_cast<uint8_t*>(tail_st) + (size_t)t * cone_ring * sb;
    uint8_t* rm = reinterpret_cast<uint8_t*>(tail_mix) + (size_t)t * cone_ring * mb;
    for (int k = 0; k < n;) {
      const int r = (p0 + k) % cone_ring, m = std::min(n - k, cone_ring - r);
      if (to_ring) cp(rs + (size_t)r * sb, rows_s + (size_t)k * sb, m * sb), cp(rm + (size_t)r * mb, rows_m + (size_t)k * mb, m * mb);
      else cp(rows_s + (size_t)k * sb, rs + (size_t)r * sb, m * sb), cp(rows_m + (size_t)k * mb, rm + (size_t)r * mb, m * mb);
      k += m;
    }
  };
  uint8_t* hsb = reinterpret_cast<uint8_t*>(hs);
  uint8_t* mfb = reinterpret_cast<uint8_t*>(mixF);
  for (int s = 0; s < S; s++) {
    const int slot = h.seq_slot[s], r0 = h.seq_row0[s], T = h.seq_row0[s + 1] - r0, c0 = h.seq_ctx0[s];
    const int end = c0 + T, first = end - kc[s] - nt[s];
    row0[s + 1] = row0[s] + kc[s] + nt[s];
    ctx0[s] = first;
    for (int i = 0; i < kc[s] + nt[s]; i++) rpos.push_back(first + i), rseq.push_back(s);
    if (nt[s]) ringcp(cslot[slot].tail, c0 - nt[s], nt[s], tmp_s + (size_t)row0[s] * sb, tmp_m + (size_t)row0[s] * mb, false);
    if (kc[s]) {
      cp(tmp_s + (size_t)(row0[s] + nt[s]) * sb, hsb + (size_t)(r0 + T - kc[s]) * sb, kc[s] * sb);
      cp(tmp_m + (size_t)(row0[s] + nt[s]) * mb, mfb + (size_t)(r0 + T - kc[s]) * mb, kc[s] * mb);
    }
  }
  for (int s = 0; s < S; s++) {  // skipped chunks: their rows into the slot's tail ring; finished cones: release
    const int slot = h.seq_slot[s], r0 = h.seq_row0[s], T = h.seq_row0[s + 1] - r0, c0 = h.seq_ctx0[s];
    ConeSlot& c = cslot[slot];
    if (kc[s] == 0 && T > 0) {
      const int k = std::min(T, cone_ring);
      ringcp(c.tail, c0 + T - k, k, hsb + (size_t)(r0 + T - k) * sb, mfb + (size_t)(r0 + T - k) * mb, true);
      if (!c.stale) c.stale = true, c.stale_start = c0, c.tail_n = 0;
      c.tail_n = std::min(cone_ring, c.tail_n + T);
      c.tail_end = c0 + T;
    } else if (c.stale) {
      const int t = c.tail;
      c = ConeSlot{};
      if (t >= 0) tail_owner[t] = -1;
    }
  }
  const int M2 = row0[S];
  if (M2) {
    cp(hs, tmp_s, (size_t)M2 * sb);
    cp(mixF, tmp_m, (size_t)M2 * mb);
  }
  for (int r : h.logit_rows) {  // logit rows: a sequence's kept rows are its chunk's last kc rows
    const int s = h.row_seq[r], r0 = h.seq_row0[s], T = h.seq_row0[s + 1] - r0, k = r - (r0 + T - kc[s]);
    if (k < 0) DIE("DS_CONE: logit row %d is outside its sequence's cone", r);
    lrows.push_back(row0[s] + nt[s] + k);
  }
  int* p = h_tab2;
  int* dp = d_tab2;
  auto put = [&](int*& dst, const std::vector<int>& v, int n) {
    dst = dp;
    memcpy(p, v.data(), v.size() * 4);
    p += n, dp += n;
  };
  put(d_rpos, rpos, rows_cap);
  put(d_rseq, rseq, rows_cap);
  put(d_srow0, row0, max_slots + 2);
  put(d_sctx0, ctx0, max_slots + 2);
  put(d_lrows, lrows, max_logits);
  CK(cudaMemcpyAsync(d_tab2, h_tab2, (size_t)(p - h_tab2) * 4, cudaMemcpyHostToDevice, st));
  hrpos = rpos, hrseq = rseq, hsrow0 = row0, hsctx0 = ctx0, hlrows = lrows;
  M = M2;
  return M2;
}

int DsModel::cone_shrink(int l, float* mixF) {
  // A sequence's rows from `first` on are exact at layer l's input when first = min over its last row and its logit
  // rows r of r - (NL - l) x (WIN - 1) (the last row alone: its last WIN + (NL - 1 - l) x (WIN - 1) rows); the
  // decoder rings' last WIN - 1 positions are inside that set at every layer.
  std::vector<int> d(S, 0), row0(S + 1, 0), ctx0(S), rpos, rseq, lrows, need(S);
  for (int s = 0; s < S; s++) need[s] = hsrow0[s + 1] - 1;
  for (int r : hlrows) need[hrseq[r]] = std::min(need[hrseq[r]], r);
  bool any = false;
  for (int s = 0; s < S; s++) {
    const int T = hsrow0[s + 1] - hsrow0[s];
    d[s] = std::max(0, need[s] - (NL - l) * (WIN - 1) - hsrow0[s]);
    any = any || d[s] > 0;
    row0[s + 1] = row0[s] + T - d[s];
    ctx0[s] = hsctx0[s] + d[s];
    for (int i = 0; i < T - d[s]; i++) rpos.push_back(ctx0[s] + i), rseq.push_back(s);
  }
  if (!any) return M;
  const int M2 = row0[S];
  static bool said = false;
  if (!said) said = true, fprintf(stderr, "ds: DS_CONE_SHRINK: layer %d keeps %d of %d rows (and fewer at later layers)\n", l, M2, M);
  for (int r : hlrows) {
    const int s = hrseq[r], k = r - hsrow0[s] - d[s];
    if (k < 0) DIE("DS_CONE_SHRINK: logit row %d is outside layer %d's cone", r, l);
    lrows.push_back(row0[s] + k);
  }
  // per-row state that crosses layers: streams, pre-mix, the index owner's top-k lists, layer 20's candidate masks.
  // Each sequence's kept rows move to the front of its run through ye (free between layers), then back.
  uint8_t* tmp = reinterpret_cast<uint8_t*>(ye);
  const size_t tmp_bytes = (size_t)rows_cap * TOPK * D * 4;
  struct PB { void* p; size_t rb; } bufs[] = {{hs, (size_t)HC * D * 2}, {mixF, (size_t)NMIX * 4}, {topk, (size_t)ITOPK * 4},
                                             {cand, (size_t)cand_ld * 4}};
  for (const PB& b : bufs) {
    if ((size_t)M2 * b.rb > tmp_bytes) DIE("DS_CONE_SHRINK: gather scratch");
    uint8_t* base = reinterpret_cast<uint8_t*>(b.p);
    for (int s = 0; s < S; s++) {
      const size_t n = (size_t)(row0[s + 1] - row0[s]) * b.rb;
      if (n) CK(cudaMemcpyAsync(tmp + (size_t)row0[s] * b.rb, base + (size_t)(hsrow0[s] + d[s]) * b.rb, n, cudaMemcpyDeviceToDevice, st));
    }
    CK(cudaMemcpyAsync(base, tmp, (size_t)M2 * b.rb, cudaMemcpyDeviceToDevice, st));
  }
  // this layer's own table region: nothing queued reads it, and the next step starts with a stream sync
  int* p = h_tab3 + (size_t)l * tab3_ints;
  int* dp = d_tab3 + (size_t)l * tab3_ints;
  int* const p0 = p;
  int* const dp0 = dp;
  auto put = [&](int*& dst, const std::vector<int>& v, int n) {
    dst = dp;
    memcpy(p, v.data(), v.size() * 4);
    p += n, dp += n;
  };
  put(d_rpos, rpos, rows_cap);
  put(d_rseq, rseq, rows_cap);
  put(d_srow0, row0, max_slots + 2);
  put(d_sctx0, ctx0, max_slots + 2);
  put(d_lrows, lrows, max_logits);
  CK(cudaMemcpyAsync(dp0, p0, (size_t)(p - p0) * 4, cudaMemcpyHostToDevice, st));
  hrpos = rpos, hrseq = rseq, hsrow0 = row0, hsctx0 = ctx0, hlrows = lrows;
  M = M2;
  return M2;
}

void DsModel::img_flags(int slot_, const std::vector<int>& f) {
  if ((int)f.size() > rows_cap) DIE("ds-vision: %zu image flags > %d rows", f.size(), rows_cap);
  img_slot = slot_;
  int* hp = h_imgf + (size_t)slot_ * rows_cap;
  memcpy(hp, f.data(), f.size() * 4);
  CK(cudaMemcpyAsync(d_imgf + (size_t)slot_ * rows_cap, hp, f.size() * 4, cudaMemcpyHostToDevice, st));
}

int DsModel::forward_local(const StepHost& h) {
  set_step(h);
  CK(cudaStreamSynchronize(st));  // h_tab / h_erows are reused: the previous step's copies are done
  // DS_CONE plan (on the state before this step): per sequence, kc of its own last rows and nt tail rows go on past
  // the midpoint. A chunk that may skip the decoder half (seq_pend 0) needs a tail ring; without one it runs whole.
  std::vector<int> kc, nt;
  bool cone_step = false;
  if (cone_mid > 0) {
    kc.assign(S, 0), nt.assign(S, 0);
    int after = 0;
    for (int s = 0; s < S; s++) {
      const int slot = h.seq_slot[s], T = h.seq_row0[s + 1] - h.seq_row0[s], ctx0 = h.seq_ctx0[s];
      int pend = s < (int)h.seq_pend.size() ? h.seq_pend[s] : 1;
      ConeSlot& c = cslot[slot];
      if (c.stale && c.tail_end != ctx0) DIE("DS_CONE: slot %d stale at %d but the next chunk starts at %d", slot, c.tail_end, ctx0);
      if (!pend && c.tail < 0) {
        for (int i = 0; i < n_tails && c.tail < 0; i++)
          if (tail_owner[i] < 0) tail_owner[i] = slot, c.tail = i;
        if (c.tail < 0) pend = 1;  // no ring free: this chunk runs the decoder half
      }
      if (!pend) {
        for (int r : h.logit_rows)
          if (r >= h.seq_row0[s] && r < h.seq_row0[s + 1]) DIE("DS_CONE: a chunk that skips the decoder wants logits");
        kc[s] = 0, nt[s] = 0, cone_step = true;
      } else if (c.stale) {
        kc[s] = std::min(T, cone_rows);
        const int avail = c.tail_n, need = std::min(cone_rows - kc[s], ctx0 - c.stale_start);
        nt[s] = std::min(cone_rows - kc[s], avail);
        if (nt[s] < need) DIE("DS_CONE: slot %d tail has %d rows, the cone needs %d", slot, nt[s], need);
        cone_step = true;
      } else {
        kc[s] = T;
      }
      after += kc[s] + nt[s];
    }
    if (after > rows_cap) DIE("DS_CONE: %d rows after the midpoint > %d (the scheduler must defer a chunk)", after, rows_cap);
  }
  engram_gather(h);
  const DsRows R = rows();
  float *mixA = mix, *mixF = mix + (size_t)rows_cap * NMIX;
  // DS_GRAPH (default 1 since 6 Dec): a decode-only step (every sequence one plain row) with nothing host-side inside
  // the layer loop runs as a CUDA graph. Byte-identical replies; served TP=2 at 16k, drafter on (steps where every
  // sequence chose depth 0 are plain): 1 / 8 / 16 agents 42.9 / 123.6 / 165.3 -> 50.6 / 143.7 / 174.6 tok/s. 0 = off.
  static const int graph_on = env_int("DS_GRAPH", 1), graph_rows = env_int("DS_GRAPH_ROWS", 64),
                   graph_bucket = env_int("DS_GRAPH_BUCKET", 4096);
  bool use_graph = graph_on && !stream && !cone_step && run_layers == NL && dump_layers.empty() && !mtp && M == S &&
                   M <= graph_rows && NLG == M && !n_vt;
  for (int s = 0; use_graph && s < S; s++) use_graph = !h.seq_spec[s] && !h.seq_npend[s];
  use_graph = use_graph && !img_step;
  auto issue = [&]() -> int {
  ds_embed(d_tok, embed, hs, M, st);
  if (img_step)  // ds-vision: image rows take their own row in all HC streams (pageable host memory, ordered on st)
    for (const EmbRun& e : h.emb)
      for (int s = 0; s < HC; s++)
        CK(cudaMemcpy2DAsync(hs + ((size_t)e.row * HC + s) * D, (size_t)HC * D * 2, e.src, (size_t)D * 2, (size_t)D * 2,
                             e.n, cudaMemcpyHostToDevice, st));
  for (int l = 0; l < run_layers; l++) {
    if (stream) load_layer(l);
    DsLayer& y = L[l];
    if (y.engram) {
      const int li = l == 1 ? 0 : 1;
      engram_upload(li);
      ds_eng_dequant(d_erows + (size_t)li * max_rows * ENG_COLS * (ENG_DIM + 8), eemb, M, st);
      lin(eemb, false, ENG_K, M, y.g_wkv, ekv, false, (HC + 1) * D);
      if (img_step) {  // ds-vision: image rows get a zero value row, so the gate adds nothing (mlx_vlm: gate 0)
        if (l >= cone_mid && cone_mid > 0) DIE("ds-vision: an Engram layer after the cone midpoint");
        for (int r = 0; r < M;) {
          if (!imgf0[r]) { r++; continue; }
          int n = 1;
          while (r + n < M && imgf0[r + n]) n++;
          CK(cudaMemset2DAsync(ekv + ((size_t)r * (HC + 1) + HC) * D, (size_t)(HC + 1) * D * 2, 0, (size_t)D * 2, n, st));
          r += n;
        }
      }
      ds_eng_gate(hs, ekv, y.g_qk, M, st);
    }
    if (cone_step && l == cone_mid) {  // exact cone: compress every row, then keep each sequence's cone
      ds_hc(hs, M, y.hc_fn[0], y.hc_scale[0], y.hc_base[0], mixF, y.attn_norm, x, mixA, st, hc_tmp);
      attn_compress(l);
      cone_compact(h, kc, nt, mixF);
      if (img_step) {  // ds-vision: the kept rows' image flags (tail rows come from skipped chunks: never image rows)
        std::vector<int> f;
        for (int s = 0; s < S; s++) {
          const int r0 = h.seq_row0[s], T = h.seq_row0[s + 1] - r0;
          for (int i = 0; i < nt[s]; i++) f.push_back(0);
          for (int i = 0; i < kc[s]; i++) f.push_back(imgf0[r0 + T - kc[s] + i]);
        }
        if ((int)f.size() != M) DIE("ds-vision: %zu flags for %d rows after the cone", f.size(), M);
        img_flags(1, f);
      }
      skip_comp = true;
      if (!M) {  // every sequence skipped the decoder half
        skip_comp = false;
        CK(cudaStreamSynchronize(st));
        return 0;
      }
    }
    // DS_CONE_SHRINK (opt-in): layer l > cone_mid of a multi-row step on the rows its exact outputs need; no drops after the first
    // MTP tap layer (the three taps share one row set)
    static const int shrink_on = env_int("DS_CONE_SHRINK", 0);
    // (layers after 20, the ratio-1 midpoint, read only layer 20's compressed rows and their own window: DS_CONE's rule)
    if (shrink_on && M > S && !img_step && run_layers == NL && l > 20 && l <= (mtp ? DsMtp::TAP0 : NL - 1))
      cone_shrink(l, mixF);
    if (mtp && l >= DsMtp::TAP0) mtp->tap(l - DsMtp::TAP0, hs, M);  // [MTP] streams entering layers 37-39
    // DS_HC_SIDE (small steps): the sublayer's mixes on a side stream, joined before the expand that reads them
    static const int hc_side = env_int("DS_HC_SIDE", 1), hc_side_rows = env_int("DS_HC_SIDE_ROWS", 16);
    const bool side = hc_side && M <= hc_side_rows;
    if (side && !st_hc) {
      CK(cudaStreamCreateWithFlags(&st_hc, cudaStreamNonBlocking));
      CK(cudaEventCreateWithFlags(&ev_hc_ready, cudaEventDisableTiming));
      CK(cudaEventCreateWithFlags(&ev_hc_done, cudaEventDisableTiming));
    }
    auto hc = [&](int sub, const float* pre, const bf16* nw, float* mo) {
      if (side) ds_hc_side(hs, M, y.hc_fn[sub], y.hc_scale[sub], y.hc_base[sub], pre, nw, x, mo, st, hc_tmp, st_hc,
                           ev_hc_ready, ev_hc_done);
      else ds_hc(hs, M, y.hc_fn[sub], y.hc_scale[sub], y.hc_base[sub], pre, nw, x, mo, st, hc_tmp);
    };
    hc(0, l ? mixF : nullptr, y.attn_norm, mixA);
    attention(l);
    skip_comp = false;
    if (side) CK(cudaStreamWaitEvent(st, ev_hc_done, 0));
    ds_expand(hs, att, mixA, M, st);
    hc(1, mixA, y.ffn_norm, mixF);
    moe(l);
    if (side) CK(cudaStreamWaitEvent(st, ev_hc_done, 0));
    ds_expand(hs, ffn, mixF, M, st);
    if (std::find(dump_layers.begin(), dump_layers.end(), l) != dump_layers.end()) {
      std::vector<bf16> tmp((size_t)M * HC * D);
      CK(cudaMemcpyAsync(tmp.data(), hs, tmp.size() * 2, cudaMemcpyDeviceToHost, st));
      CK(cudaStreamSynchronize(st));
      std::vector<float>& dst = dump_h[l];
      dst.resize(tmp.size());
      for (size_t i = 0; i < tmp.size(); i++) dst[i] = __bfloat162float(tmp[i]);
    }
    if (stream) free_layer(l);
  }
  if (mtp && run_layers == NL) mtp->ingest();  // [MTP] context keys of the step's last rows
  if (run_layers < NL || !NLG) {
    CK(cudaStreamSynchronize(st));
    return 0;
  }
  ds_hc(hs, M, nullptr, nullptr, nullptr, mixF, final_norm, x, nullptr, st);
  ds_gather_rows(x, D, d_lrows, NLG, xn, st);
  float* lo = world > 1 && rank > 0 ? ltmp : logits;
  const int ldl = world > 1 && rank > 0 ? Vl : VOC;
  for (int r0 = 0; r0 < NLG; r0 += 64) {  // skinny passes: no reconstruct scratch for the head
    X3Scratch s2 = xs;
    s2.wq = nullptr;
    x3_linear(xn + (size_t)r0 * D, false, D, std::min(64, NLG - r0), head, lo + (size_t)r0 * ldl, true, ldl, false, s2, st);
  }
  if (world > 1) {  // rank 1's half to rank 0 (world is 1 or 2)
    if (ncclGroupStart() != ncclSuccess) DIE("ncclGroupStart");
    float* rx = ltmp ? ltmp : ye;  // rank 0: see load()
    const ncclResult_t e = rank == 0 ? ncclRecv(rx, (size_t)NLG * Vl, ncclFloat32, 1, (ncclComm_t)nccl, st)
                                     : ncclSend(ltmp, (size_t)NLG * Vl, ncclFloat32, 0, (ncclComm_t)nccl, st);
    if (e != ncclSuccess || ncclGroupEnd() != ncclSuccess) DIE("logits: ncclSend / ncclRecv");
    if (rank == 0)
      CK(cudaMemcpy2DAsync(logits + Vl, (size_t)VOC * 4, rx, (size_t)Vl * 4, (size_t)Vl * 4, NLG,
                           cudaMemcpyDeviceToDevice, st));
  }
  if (logits) ds_argmax(logits, VOC, NLG, d_argmax, st);
  return NLG;
  };
  int n;
  if (use_graph) {
    engram_upload(0), engram_upload(1);  // the host reads finish before the replay
    eng_ready = true;
    graph_send = std::min(max_ctx, (max_send + graph_bucket - 1) / graph_bucket * graph_bucket);
    graph_run({M, S, NLG, n_lat2, graph_send}, issue);
    graph_send = 0, eng_ready = false;
    n = NLG;
  } else {
    n = issue();
    if (!n) return 0;
  }
  CK(cudaMemcpyAsync(h_argmax.data(), d_argmax, NLG * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  return n;
}

// DS_GRAPH cache (fn_model's pattern): the first sighting of a key runs directly (one-time setup such as kernel
// attributes happens outside a capture), the second captures and instantiates, later ones replay. Both ranks see the
// same steps in the same order, so they capture and replay the same graphs and the captured collectives pair up.
void DsModel::graph_run(const GraphKey& k, const std::function<int()>& issue) {
  static const int cap = env_int("DS_GRAPH_CAP", 32);
  static const int capture = env_int("DS_GRAPH_CAPTURE", 1);  // 0: the graph path's launch shapes without capturing
  GraphEnt& e = graphs[k];
  e.used = ++graph_tick;
  if (!e.ex) {
    if (++e.seen < 2 || !capture) {
      issue();
      return;
    }
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    issue();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&e.ex, g, 0));
    CK(cudaGraphDestroy(g));
    graph_captures++;
    int live = 0;
    for (auto& kv : graphs) live += kv.second.ex != nullptr;
    if (live > cap) {  // drop the least recently used executable
      CK(cudaStreamSynchronize(st));
      GraphEnt* lru = nullptr;
      for (auto& kv : graphs)
        if (kv.second.ex && &kv.second != &e && (!lru || kv.second.used < lru->used)) lru = &kv.second;
      if (lru) {
        CK(cudaGraphExecDestroy(lru->ex));
        lru->ex = nullptr;
        lru->seen = 0;
      }
    }
  }
  CK(cudaGraphLaunch(e.ex, st));
  graph_replays++;
}

// The KV source's compressor: pool rows and index keys of this step's rows (x = the layer's normed input). DS_CONE runs
// it on every row at the midpoint before the step shrinks to the cone (skip_comp then skips it in attention()).
void DsModel::attn_compress(int l) {
  DsLayer& y = L[l];
  const DsRows R = rows();
  {
    const int ks = y.kvslot;
    int n = M;
    const int* rmap = nullptr;
    if (y.ratio == 1) {
      lin(x, false, D, M, y.c_wkv, lat, false, HD);
      ds_rmsnorm(lat, HD, lat, HD, y.c_norm, M, HD, st);
    } else {
      lin(x, false, D, M, y.c_wkv, ckv, true, HD);
      lin(x, false, D, M, y.c_wgate, csc, true, HD);
      if (n_vt) spec_tape(ks);  // [MTP] verify rows' compressor kv / gate (the fold rebuilds the pending row)
      ds_compress2(ckv, csc, d_lat2, n_lat2, R, S, pend_kv + (size_t)ks * (max_slots + n_snap) * HD,
                   pend_sc + (size_t)ks * (max_slots + n_snap) * HD, y.c_norm, lat, st);
      n = n_lat2;
      rmap = d_lat2;
    }
    if (n) {
      bf16* ik = qi;  // scratch: [n][128]
      lin(lat, false, HD, n, y.i_wk, ik, false, ID);
      ds_rmsnorm(ik, ID, ik, ID, y.i_knorm, n, ID, st);
      ds_rope_store(ik, n, ID, rmap, R, y.ratio, rope_comp, true, ikey[ks], rpp[ks], st);
      if (kv8) ds_rope_store8(lat, n, rmap, R, y.ratio, rope_comp, poolb(ks), rpp[ks], st);
      else ds_rope_store(lat, n, HD, rmap, R, y.ratio, rope_comp, true, pool[ks], rpp[ks], st);
    }
  }
}

// DS_TOPK_CHECK=1: the GPU's index top-k (and the layer-20 candidate mask) against a host implementation of the Mac
// engine's rule (dsv41 select): score descending, ties to the lower index, -0 as +0; nv <= 512 emits 0..nv-1 in order;
// chosen -inf keys dropped, the rest ascending and front-packed. Candidate blocks (only when blocks > 2048): the block of
// key nv-1 first, then block max descending, ties to the lower block; only blocks with a real max.
void DsModel::topk_check(int l, int r0, int nr, int ld) {
  CK(cudaStreamSynchronize(st));
  const DsLayer& y = L[l];
  const int cld = cand_ld * 32;  // bits per row
  std::vector<float> sc((size_t)nr * ld);
  std::vector<int> tk((size_t)nr * ITOPK);
  std::vector<uint32_t> cw((size_t)nr * cand_ld);
  CK(cudaMemcpy(sc.data(), isc, sc.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(tk.data(), topk + (size_t)r0 * ITOPK, tk.size() * 4, cudaMemcpyDeviceToHost));
  if (y.cand_src) CK(cudaMemcpy(cw.data(), cand + (size_t)r0 * cand_ld, cw.size() * 4, cudaMemcpyDeviceToHost));
  std::vector<uint8_t> cm((size_t)nr * cld);
  for (size_t i = 0; i < cm.size(); i++) cm[i] = (cw[i / 32] >> (i % 32)) & 1;
  auto fold = [](float v) { return v == 0.f ? 0.f : v; };
  long bad_rows = 0, bad_cand = 0;
  for (int i = 0; i < nr; i++) {
    const int r = r0 + i;
    const int s = hrseq[r], send = hsctx0[s] + hsrow0[s + 1] - hsrow0[s];
    const int n = send / y.ratio, nv = (hrpos[r] + 1) / y.ratio;
    const float* rs = sc.data() + (size_t)i * ld;
    std::vector<int> want;
    if (nv <= ITOPK) {
      for (int i = 0; i < nv; i++) want.push_back(i);
    } else {
      std::vector<int> idx(n);
      for (int i = 0; i < n; i++) idx[i] = i;
      std::partial_sort(idx.begin(), idx.begin() + ITOPK, idx.end(), [&](int a, int b) {
        const float fa = fold(rs[a]), fb = fold(rs[b]);
        return fa > fb || (fa == fb && a < b);
      });
      for (int i = 0; i < ITOPK; i++)
        if (idx[i] < nv && rs[idx[i]] != -INFINITY) want.push_back(idx[i]);
      std::sort(want.begin(), want.end());
    }
    want.resize(ITOPK, -1);
    if (memcmp(want.data(), tk.data() + (size_t)i * ITOPK, ITOPK * 4)) bad_rows++;
    if (y.cand_src) {
      const int nb = (n + CBS - 1) / CBS, last = nv >= 1 ? (nv - 1) / CBS : -1;
      std::vector<float> bm(nb, -INFINITY);
      for (int t = 0; t < n; t++) bm[t / CBS] = std::max(bm[t / CBS], fold(rs[t]));
      std::vector<uint8_t> w(cld, 0);
      if (nb <= CBLK) {
        for (int b = 0; b < nb; b++) w[b] = bm[b] > -INFINITY;
      } else {
        std::vector<int> idx(nb);
        for (int b = 0; b < nb; b++) idx[b] = b;
        auto key = [&](int b) { return b == last ? INFINITY : bm[b]; };
        std::partial_sort(idx.begin(), idx.begin() + CBLK, idx.end(), [&](int a, int b) {
          const float fa = key(a), fb = key(b);
          return fa > fb || (fa == fb && a < b);
        });
        for (int i = 0; i < CBLK; i++)
          if (bm[idx[i]] > -INFINITY) w[idx[i]] = 1;
      }
      if (memcmp(w.data(), cm.data() + (size_t)i * cld, cld)) bad_cand++;
    }
  }
  fprintf(stderr, "ds: DS_TOPK_CHECK layer %d: rows %d..%d, top-k mismatches %ld%s\n", l, r0, r0 + nr, bad_rows,
          y.cand_src ? (", candidate-mask mismatches " + std::to_string(bad_cand)).c_str() : "");
}

void DsModel::attention(int l) {
  DsLayer& y = L[l];
  const DsRows R = rows();
  const float* table = y.ratio ? rope_comp : rope_main;
  lin(x, false, D, M, y.wq_a, qa, false, QL);
  ds_rmsnorm(qa, QL, qr, QL, y.q_norm, M, QL, st);
  lin(qr, false, QL, M, y.wq_b, q, false, Hl * HD);
  ds_rope(q, M, Hl, HD, d_rpos, nullptr, 1, table, false, st);
  lin(x, false, D, M, y.wkv, kvw, false, HD);
  ds_rmsnorm(kvw, HD, kvw, HD, y.kv_norm, M, HD, st);
  ds_rope(kvw, M, 1, HD, d_rpos, nullptr, 1, table, false, st);
  if (y.kv_owner && !skip_comp) attn_compress(l);
  if (y.idx_owner) {
    lin(qr, false, QL, M, y.i_wq_b, qi, false, IH * ID);
    ds_rope(qi, M, IH, ID, d_rpos, nullptr, 1, rope_comp, false, st);
    ds_gemv_f16(x, D, y.i_wp, iw, M, IH, D, st);
    // scores, candidate blocks and top-k per tile of rows: each row's result depends only on its own scores, so the
    // tiling is byte-identical to one pass (30 Nov); the tile is as many rows as fit the score scratch at this step's
    // longest sequence
    const int nk = (graph_send ? graph_send : max_send) / y.ratio + 1, ld = (nk + 63) / 64 * 64;
    const int tile = (int)std::max<size_t>(1, isc_elems / ld);
    static const bool tcheck = env_int("DS_TOPK_CHECK", 0) != 0;
    for (int r0 = 0; r0 < M; r0 += tile) {
      const int nr = std::min(tile, M - r0);
      ds_iscore(qi, iw, ikey[y.kvslot], rpp[y.kvslot], R, y.ratio, y.use_cand ? cand : nullptr, cand_ld, isc, ld, r0,
                nr, nk, st);
      if (y.cand_src) ds_cand(isc, ld, R, y.ratio, cand, cand_ld, r0, nr, st);
      ds_topk(isc, ld, R, y.ratio, topk, r0, nr, st);
      if (tcheck && M <= 64) topk_check(l, r0, nr, ld);  // decode-sized steps (a host sort per row)
    }
  }
  bf16* ring_l = ring + (size_t)l * (max_slots + n_snap) * RING * HD;
  if (l2pf && M <= 64)  // during the attention core: this layer's output projections
    prefetch({{y.wo_a.tr, y.wo_a.tr_stride() * y.wo_a.E * 4}, {y.wo_b.tr, y.wo_b.tr_stride() * 4}});
  ds_attn(q, kvw, ring_l, y.ratio ? pool_arg(y.kvslot) : nullptr, y.ratio ? rpp[y.kvslot] : 0, y.ratio ? topk : nullptr,
          y.sink, R, table, Hl, max_slots, o, M, st, xs.part, xs.part_elems);  // part: DS_ATTN_SPLIT scratch
  ds_ring_store(kvw, ring_l, R, M, st);
  // DS_FUSE_SMALL at one row: the OGl output groups in one grouped launch (row g = group g, its own suh / svh via
  // row_e, the K split x3_linear picks for one group): byte-identical to the per-group launches below
  auto pf_ffn = [&] {  // during the all-reduce and the FFN's mHC: the router table and the shared expert
    if (l2pf && M <= 64)
      prefetch({{y.gate_w, (size_t)NE * D * 2}, {y.s_w1.tr, y.s_w1.tr_stride() * 4}, {y.s_w3.tr, y.s_w3.tr_stride() * 4},
                {y.s_w2.tr, y.s_w2.tr_stride() * 4}});
  };
  if (fuse_small && M == 1 && wo_a_fused(y)) {
    lin(oa, false, OGl * OL, M, y.wo_b, att, true, D);
    pf_ffn();
    allreduce(att, (size_t)M * D);
    return;
  }
  for (int gi = 0; gi < OGl; gi++) {
    X3W v = y.wo_a;
    v.tr += v.tr_stride() * gi;
    v.suh += (size_t)gi * v.K;
    v.svh += (size_t)gi * v.N;
    v.E = 1;
    lin(o + (size_t)gi * (H / OG) * HD, false, Hl * HD, M, v, oa + (size_t)gi * OL, false, OGl * OL);
  }
  lin(oa, false, OGl * OL, M, y.wo_b, att, true, D);
  pf_ffn();
  allreduce(att, (size_t)M * D);
}

void DsModel::prefetch(std::initializer_list<std::pair<const void*, size_t>> regions) {
  if (!st_pf) {
    CK(cudaStreamCreateWithFlags(&st_pf, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_pf, cudaEventDisableTiming));
  }
  CK(cudaEventRecord(ev_pf, st));  // start once the main stream reaches this point
  CK(cudaStreamWaitEvent(st_pf, ev_pf, 0));
  for (auto& [p, n] : regions) ds_l2_prefetch(p, n, st_pf);
}

// x3_linear's K split for a dense pass of M rows (the part-scratch limit included): the fused paths must match it
static int dense_ks(int M, const X3W& w, size_t part_elems, int copies) {
  int ks = x3_pick_ksplit(M, w);
  if ((size_t)ks * M * w.N > part_elems) ks = (int)(part_elems / ((size_t)M * w.N));
  return (size_t)ks * copies * M * w.N <= part_elems && ks >= 1 ? ks : 0;
}
// DS_FUSE_SMALL: two same-shaped dense linears of one input (shared expert w1 / w3) in one launch; false: not taken
bool DsModel::lin_dual(const bf16* in, int ldx, int rows, const X3W& a, const X3W& b, bf16* oa_, bf16* ob, int ldo) {
  if (rows > 64 || a.K != b.K || a.N != b.N || a.hb != b.hb || a.cb != b.cb || a.E != 1 || b.E != 1 || a.dw || b.dw) return false;
  const int ks = dense_ks(rows, a, xs.part_elems, 2);
  if (!ks || (size_t)2 * rows * a.K > xs.xh_elems) return false;
  x3_had_in(in, false, ldx, rows, a, xs.xh, st);
  x3_had_in(in, false, ldx, rows, b, xs.xh + (size_t)rows * a.K, st);
  X3W w = a;
  w.tr_hi = b.tr, w.e_hi = 1;
  const int k2 = x3_mm(xs.xh, w, dual_jobs + 2 * rows, nullptr, 2, rows, xs.part, (size_t)2 * rows * a.N, ks, st);
  x3_had_out(xs.part, (size_t)2 * rows * a.N, k2, rows, a, oa_, false, ldo, false, st);
  x3_had_out(xs.part + (size_t)rows * a.N, (size_t)2 * rows * a.N, k2, rows, b, ob, false, ldo, false, st);
  return true;
}
// DS_FUSE_SMALL, one row: wo_a's OGl groups (o's head groups) -> oa in one grouped launch
bool DsModel::wo_a_fused(const DsLayer& y) {
  X3W v = y.wo_a;  // E = OGl groups, contiguous
  X3W one = v;
  one.E = 1;
  const int ks = dense_ks(1, one, xs.part_elems, OGl);
  if (!ks || (size_t)OGl * v.K > xs.xh_elems) return false;
  // o row 0 as OGl rows of (H / OG) * HD = v.K values: row g reads group g's slice with group g's suh
  x3_had_in(o, false, (H / OG) * HD, OGl, v, xs.xh, st, nullptr, d_iota);
  const int k2 = x3_mm(xs.xh, v, grp_jobs, nullptr, OGl, 1, xs.part, (size_t)OGl * v.N, ks, st);
  x3_had_out(xs.part, (size_t)OGl * v.N, k2, OGl, v, oa, false, OL, false, st, nullptr, d_iota);
  return true;
}

void DsModel::moe(int l) {
  DsLayer& y = L[l];
  const int P = M * TOPK;
  float* rw = wts;
  float* pw = wts + (size_t)rows_cap * TOPK;
  int* pos_of = sel + (size_t)rows_cap * TOPK;
  ds_gemv_f16(x, D, y.gate_w, rlog, M, NE, D, st);
  if (img_step && y.gate_bvl)  // ds-vision: image rows select with bias_vl; text-only steps run ds_route as before
    ds_route_vl(rlog, y.gate_b, y.gate_bvl, d_imgf + (size_t)img_slot * rows_cap, sel, rw, M, st);
  else
    ds_route(rlog, y.gate_b, sel, rw, M, st);
  ds_moe_group(sel, rw, M, cnt, offs, pair_row, pair_e, pw, pos_of, jobs, njobs, st);
  // shared expert -> ffn (fp32; rounded to bf16 like the reference when nothing is split)
  if (!(fuse_small && lin_dual(x, D, M, y.s_w1, y.s_w3, g, u, Il))) {  // DS_FUSE_SMALL: one launch for both
    lin(x, false, D, M, y.s_w1, g, false, Il);
    lin(x, false, D, M, y.s_w3, u, false, Il);
  }
  ds_swiglu(g, u, nullptr, act, M, Il, st);
  lin(act, false, Il, M, y.s_w2, ffn, true, D);
  if (world == 1) ds_round_bf16(ffn, (size_t)M * D, st);
  // routed experts, grouped by expert
  const int njmax = std::min(NE, P);
  auto grouped = [&](const X3W& w, const void* in, int ldin, half* xh, void* out, bool of32, int ldo) {
    x3_had_in(in, false, ldin, P, w, xh, st, in == x ? pair_row : nullptr, pair_e);
    int ks = 1;
    // [MTP] decode / verify-sized steps (<= DS_MOE_KS_ROWS rows, default 64: the dense linears' per-row limit) keep it;
    // was <= 96 pairs (16 rows), so 4+ drafted streams' verify steps took another split than plain decode (gate-3
    // control, 30 Nov: drafted vs plain diverged beyond plain vs plain only at N >= 4)
    static const int ks_rows = env_int("DS_MOE_KS_ROWS", 64);
    if (P <= std::max(96, ks_rows * TOPK)) {
      // the K split depends only on the matrix (sized for one token's TOPK experts), not on the step's pairs, so a
      // row's result does not change with what else is in the step (batch invariance; ds_check ragged, 29 Nov)
      const int ctas = TOPK * cdiv(w.N / 16, 8);
      ks = std::max(1, std::min(96 / std::max(1, ctas) + 1, std::max(1, w.K / 16 / 8)));
    }
    while ((size_t)ks * P * w.N > part2_elems && ks > 1) ks--;
    // an expert gets at most one row per token: M < 64 rows picks the narrower row tile (decode: MT 1 instead of 4;
    // same per-element math, 28 Nov). DS_MOE_MT64=1 restores the fixed 64.
    // DS_MOE_TILE (16 | 32 | 64, default 64): the largest row tile for the grouped launch; larger jobs loop over
    // passes (each pass re-decodes the trellis). Per-row math is the same at any tile.
    static const bool mt64 = env_int("DS_MOE_MT64", 0) != 0;
    static const int tile = env_int("DS_MOE_TILE", 64);
    ks = x3_mm(xh, w, jobs, njobs, njmax, mt64 ? 64 : std::min(tile, M), part2, (size_t)P * w.N, ks, st);
    x3_had_out(part2, (size_t)P * w.N, ks, P, w, out, of32, ldo, false, st, nullptr, pair_e);
  };
  // DS_MOE_FUSE13=1 (small steps): w1 and w3 in one grouped launch (twice the CTAs; the same tiles, K split and
  // per-element order as two launches: byte-identical)
  static const int fuse13 = env_int("DS_MOE_FUSE13", 0);
  const int ks13 = [&] {
    const X3W& w = y.e_w1;
    const int ctas = TOPK * cdiv(w.N / 16, 8);
    return std::max(1, std::min(96 / std::max(1, ctas) + 1, std::max(1, w.K / 16 / 8)));
  }();
  static const int ks_rows13 = env_int("DS_MOE_KS_ROWS", 64);
  if (fuse13 && P <= std::max(96, ks_rows13 * TOPK) && (size_t)ks13 * 2 * P * y.e_w1.N <= part2_elems &&
      y.e_w1.K == y.e_w3.K && y.e_w1.N == y.e_w3.N && y.e_w1.hb == y.e_w3.hb) {
    x3_had_in(x, false, D, P, y.e_w1, xh1, st, pair_row, pair_e);
    x3_had_in(x, false, D, P, y.e_w3, xh1 + (size_t)P * D, st, pair_row, pair_e);  // rows [P, 2P): this step's P
    ds_moe_dup_jobs(jobs, njobs, jobs13, njobs13, NE, P, st);
    X3W w = y.e_w1;
    w.tr_hi = y.e_w3.tr, w.e_hi = NE;
    static const bool mt64 = env_int("DS_MOE_MT64", 0) != 0;
    static const int tile = env_int("DS_MOE_TILE", 64);
    const int ks = x3_mm(xh1, w, jobs13, njobs13, 2 * std::min(NE, P), mt64 ? 64 : std::min(tile, M), part2,
                         (size_t)2 * P * w.N, ks13, st);
    x3_had_out(part2, (size_t)2 * P * w.N, ks, P, y.e_w1, g, false, Il, false, st, nullptr, pair_e);
    x3_had_out(part2 + (size_t)P * w.N, (size_t)2 * P * w.N, ks, P, y.e_w3, u, false, Il, false, st, nullptr, pair_e);
  } else {
    grouped(y.e_w1, x, D, xh1, g, false, Il);
    grouped(y.e_w3, x, D, xh3, u, false, Il);
  }
  ds_swiglu(g, u, pw, act, P, Il, st);
  grouped(y.e_w2, act, Il, xh1, ye, true, D);
  ds_moe_combine(ye, pos_of, ffn, M, world == 1, st);
  if (l2pf && M <= 64 && l + 1 < run_layers && L[l + 1].loaded) {  // the next layer's first projections
    const DsLayer& n = L[l + 1];
    prefetch({{n.wq_a.tr, n.wq_a.tr_stride() * 4}, {n.wkv.tr, n.wkv.tr_stride() * 4}, {n.wq_b.tr, n.wq_b.tr_stride() * 4}});
  }
  allreduce(ffn, (size_t)M * D);
}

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
#include <deque>
#include <mutex>
#include <thread>
#include <fstream>
#include <sstream>

#include "ds_kernels.h"
#include "json.h"

using namespace ds;

namespace {
enum { CTL_STEP = 1, CTL_QUIT = 2, CTL_COPY_SLOT = 3, CTL_RESET_SLOT = 4 };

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
      const size_t n = b->v.size(), i0 = b->next.fetch_add(CH);
      if (i0 >= n) {  // exhausted: retire it from the queue (once) and look again
        std::lock_guard<std::mutex> g(mu);
        if (!q.empty() && q.front() == b) q.pop_front();
        continue;
      }
      const size_t i1 = std::min(n, i0 + CH);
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
  const DsTensor& t0 = T(name(lo_e) + ".trellis");
  if (t0.dtype != "I16" || t0.shape.size() != 3) DIE("%s: bad trellis", name(lo_e).c_str());
  const int KT = (int)t0.shape[0], NT = (int)t0.shape[1], bits = (int)t0.shape[2] / 16;
  if (!has(name(lo_e) + ".mul1")) DIE("%s: only the mul1 codebook is supported", name(lo_e).c_str());
  X3W w;
  w.bits = bits;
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
  const size_t tb = (size_t)32 * bits;  // bytes per tile
  const size_t per = w.tr_stride() * 4;
  uint32_t* dtr = dalloc<uint32_t>(w.tr_stride() * E);
  half* dsu = dalloc<half>((size_t)E * w.K);
  half* dsv = dalloc<half>((size_t)E * w.N);
  al.push_back(dtr), al.push_back(dsu), al.push_back(dsv);
  for (int e = 0; e < E; e++) {
    const std::string nm = name(lo_e + e);
    const DsTensor& tt = T(nm + ".trellis");
    if ((int)tt.shape[0] != KT || (int)tt.shape[1] != NT || (int)tt.shape[2] != bits * 16)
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
                   int max_logits_, int max_slots_, int max_ctx_, int n_snap_) {
  const double t0 = now_s();
  max_rows = max_rows_, max_logits = max_logits_, max_slots = max_slots_, max_ctx = max_ctx_, n_snap = n_snap_;
  const int nst = max_slots + n_snap;  // state slots
  n_pages = nst + 8;
  h_block_table.assign((size_t)max_slots * max_pages, 0);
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
  tp_init();
  // global weights
  std::vector<void*> gal;
  embed = up_plain<bf16>("embed.weight", "BF16", gal);
  final_norm = up_plain<bf16>("norm.weight", "BF16", gal);
  head = up_x3("head", world > 1 ? NCOL : WHOLE, rank * Vl, Vl, gal);
  if (!stream)
    for (int l = 0; l < run_layers; l++) load_layer(l);
  // state
  ring = dalloc<bf16>((size_t)NL * nst * WIN * HD);
  CK(cudaMemset(ring, 0, (size_t)NL * nst * WIN * HD * 2));  // DS_CONE: rows outside the cone may read unwritten slots
  cslot.assign(nst, ConeSlot{});
  if (cone_mid > 0) {
    tail_owner.assign(n_tails, -1);
    tail_st = dalloc<bf16>((size_t)n_tails * cone_ring * HC * D);
    tail_mix = dalloc<float>((size_t)n_tails * cone_ring * NMIX);
  }
  for (int i = 0; i < NSRC; i++) {
    cap[i] = max_ctx / ratio[kv_src_l[i]] + 1;
    pool[i] = dalloc<bf16>((size_t)nst * cap[i] * HD);
    ikey[i] = dalloc<bf16>((size_t)nst * cap[i] * ID);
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
  d_tab = dalloc<int>((size_t)8 * R + 8 * (max_slots + 2) + max_logits + 64);
  CK(cudaMallocHost(&h_tab, ((size_t)8 * R + 8 * (max_slots + 2) + max_logits + 64) * 4));
  d_tab2 = dalloc<int>((size_t)8 * R + 8 * (max_slots + 2) + max_logits + 64);
  CK(cudaMallocHost(&h_tab2, ((size_t)8 * R + 8 * (max_slots + 2) + max_logits + 64) * 4));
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
  ckv = dalloc<float>((size_t)R * HD);
  csc = dalloc<float>((size_t)R * HD);
  iw = dalloc<float>((size_t)R * IH);
  max_keys = max_ctx;
  isc = dalloc<float>((size_t)R * max_keys);
  rlog = dalloc<float>((size_t)R * NE);
  wts = dalloc<float>((size_t)R * TOPK * 2);  // [P] route weights | [P] pair weights
  ye = dalloc<float>((size_t)P * D);
  ltmp = dalloc<float>((size_t)max_logits * Vl * world);
  logits = dalloc<float>((size_t)max_logits * VOC);
  topk = dalloc<int>((size_t)R * ITOPK);
  sel = dalloc<int>((size_t)P * 2);  // sel | pos_of
  cnt = dalloc<int>(NE);
  offs = dalloc<int>(NE);
  pair_row = dalloc<int>(P);
  pair_e = dalloc<int>(P);
  njobs = dalloc<int>(1);
  jobs = dalloc<X3Job>(NE + 1);
  cand = dalloc<uint8_t>((size_t)R * (max_keys / CBS + 1));
  d_argmax = dalloc<int>(max_logits);
  h_argmax.resize(max_logits);
  xh1 = dalloc<half>((size_t)P * D);
  xh3 = dalloc<half>((size_t)P * D);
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
  CK(cudaMallocHost(&h_erows, (size_t)2 * R * ENG_COLS * (ENG_DIM + 8)));
  d_erows = dalloc<uint8_t>((size_t)2 * R * ENG_COLS * (ENG_DIM + 8));
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  CK(cudaDeviceSynchronize());
  fprintf(stderr, "ds: loaded in %.1f s: world %d rank %d, weights %.2f GiB, device %.2f GiB, %s\n", now_s() - t0,
          world, rank, weight_bytes / 1073741824.0, DevMem::total() / 1073741824.0,
          stream ? "streaming layers" : "resident");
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
    y.i_wk = up_x3(P + "attn.indexer.wk", WHOLE, 0, 0, al);
    y.i_knorm = up_plain<bf16>(P + "attn.indexer.k_norm.weight", "BF16", al);
  }
  if (y.idx_owner) {
    y.i_wq_b = up_x3(P + "attn.indexer.wq_b", WHOLE, 0, 0, al);
    y.i_wp = up_plain<half>(P + "attn.indexer.weights_proj.weight", "F16", al);
  }
  y.gate_w = up_plain<half>(P + "ffn.gate.weight", "F16", al);
  y.gate_b = up_f32(P + "ffn.gate.bias", al);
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
    if (tq.dtype != "F32" || tk.dtype != "F32") DIE("Engram q/k weights: expected F32");
    read(tq, 0, qw.size() * 4, qw.data());
    read(tk, 0, kw.size() * 4, kw.data());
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
    if (hdr[0] == CTL_COPY_SLOT) {
      copy_slot(b[0], b[1]);
      continue;
    }
    if (hdr[0] == CTL_RESET_SLOT) {
      reset_slot(b[0]);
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
    ctl_send(CTL_STEP, b);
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
    CK(cudaMemcpyAsync(ring + ((size_t)l * nst + dst) * WIN * HD, ring + ((size_t)l * nst + src) * WIN * HD,
                       (size_t)WIN * HD * 2, cudaMemcpyDeviceToDevice, st));
  for (int i = 0; i < NSRC; i++) {
    const size_t rows = std::min<size_t>(cap[i], (size_t)len / ratio[kv_src_l[i]] + 1);
    CK(cudaMemcpyAsync(pool[i] + (size_t)dst * cap[i] * HD, pool[i] + (size_t)src * cap[i] * HD, rows * HD * 2,
                       cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(ikey[i] + (size_t)dst * cap[i] * ID, ikey[i] + (size_t)src * cap[i] * ID, rows * ID * 2,
                       cudaMemcpyDeviceToDevice, st));
  }
  for (int i = 0; i < 3; i++) {
    CK(cudaMemcpyAsync(pend_kv + ((size_t)i * nst + dst) * HD, pend_kv + ((size_t)i * nst + src) * HD, HD * 4,
                       cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(pend_sc + ((size_t)i * nst + dst) * HD, pend_sc + ((size_t)i * nst + src) * HD, HD * 4,
                       cudaMemcpyDeviceToDevice, st));
  }
  eng_hist[dst] = eng_hist[src];
  slot_len[dst] = len;
}

// ---------------------------------------------------------------- step
void DsModel::set_step(const StepHost& h) {
  M = (int)h.tokens.size();
  S = (int)h.seq_slot.size();
  NLG = (int)h.logit_rows.size();
  if (M > max_rows || NLG > max_logits) DIE("step too large: %d rows, %d logits", M, NLG);
  hrpos = h.row_pos, hrseq = h.row_seq, hsrow0 = h.seq_row0, hsctx0 = h.seq_ctx0, hsslot = h.seq_slot;
  std::vector<int> send(S), lat2;
  max_send = 0;
  for (int s = 0; s < S; s++) {
    // verify blocks would need the ring / pending row / Engram history kept pending (DSpark: not implemented)
    if (h.seq_spec[s] || h.seq_npend[s]) DIE("DeepSeek: verify blocks are not supported yet");
    send[s] = h.seq_ctx0[s] + h.seq_row0[s + 1] - h.seq_row0[s];
    max_send = std::max(max_send, send[s]);
    if (send[s] > max_ctx) DIE("sequence beyond MAX_CTX (%d > %d)", send[s], max_ctx);
    if (h.seq_slot[s] >= max_slots + n_snap) DIE("slot %d out of range", h.seq_slot[s]);
    slot_len[h.seq_slot[s]] = send[s];
  }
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
  put(d_tok, h.tokens, rows_cap);
  put(d_rpos, h.row_pos, rows_cap);
  put(d_rseq, h.row_seq, rows_cap);
  put(d_lat2, lat2, rows_cap);
  put(d_sslot, h.seq_slot, max_slots + 2);
  put(d_srow0, h.seq_row0, max_slots + 2);
  put(d_sctx0, h.seq_ctx0, max_slots + 2);
  put(d_send, send, max_slots + 2);
  put(d_lrows, h.logit_rows, max_logits);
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
    auto cid_at = [&](int pos) -> int {  // compressed id at absolute position pos (pos >= max(0, ctx0 - 3))
      if (pos >= ctx0) return tmap[h.tokens[r0 + pos - ctx0]];
      return hist[ctx0 - 1 - pos];
    };
    for (int r = r0; r < r1; r++) {
      const int pos = ctx0 + r - r0;
      int64_t tok[4];
      bool blocked = false;
      for (int k = 0; k < 4; k++) {
        blocked = blocked || pos < k;
        tok[k] = blocked ? pad_cid : cid_at(pos - k);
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
void DsModel::engram_upload(int li) {
  if (!eng_pool) return;
  const size_t rb = (size_t)ENG_COLS * (ENG_DIM + 8);
  eng_pool->wait(&eng_batch[li]);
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
  hrpos = rpos, hrseq = rseq, hsrow0 = row0, hsctx0 = ctx0;
  M = M2;
  return M2;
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
  const DsRows R{d_rpos, d_rseq, d_sslot, d_srow0, d_sctx0, d_send};
  float *mixA = mix, *mixF = mix + (size_t)rows_cap * NMIX;
  ds_embed(d_tok, embed, hs, M, st);
  for (int l = 0; l < run_layers; l++) {
    if (stream) load_layer(l);
    DsLayer& y = L[l];
    if (y.engram) {
      const int li = l == 1 ? 0 : 1;
      engram_upload(li);
      ds_eng_dequant(d_erows + (size_t)li * max_rows * ENG_COLS * (ENG_DIM + 8), eemb, M, st);
      lin(eemb, false, ENG_K, M, y.g_wkv, ekv, false, (HC + 1) * D);
      ds_eng_gate(hs, ekv, y.g_qk, M, st);
    }
    if (cone_step && l == cone_mid) {  // exact cone: compress every row, then keep each sequence's cone
      ds_hc(hs, M, y.hc_fn[0], y.hc_scale[0], y.hc_base[0], mixF, y.attn_norm, x, mixA, st);
      attn_compress(l);
      cone_compact(h, kc, nt, mixF);
      skip_comp = true;
      if (!M) {  // every sequence skipped the decoder half
        skip_comp = false;
        CK(cudaStreamSynchronize(st));
        return 0;
      }
    }
    ds_hc(hs, M, y.hc_fn[0], y.hc_scale[0], y.hc_base[0], l ? mixF : nullptr, y.attn_norm, x, mixA, st);
    attention(l);
    skip_comp = false;
    ds_expand(hs, att, mixA, M, st);
    ds_hc(hs, M, y.hc_fn[1], y.hc_scale[1], y.hc_base[1], mixA, y.ffn_norm, x, mixF, st);
    moe(l);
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
  if (run_layers < NL || !NLG) {
    CK(cudaStreamSynchronize(st));
    return 0;
  }
  ds_hc(hs, M, nullptr, nullptr, nullptr, mixF, final_norm, x, nullptr, st);
  ds_gather_rows(x, D, d_lrows, NLG, xn, st);
  float* lo = world > 1 ? ltmp + (size_t)rank * NLG * Vl : logits;
  const int ldl = world > 1 ? Vl : VOC;
  for (int r0 = 0; r0 < NLG; r0 += 64) {  // skinny passes: no reconstruct scratch for the head
    X3Scratch s2 = xs;
    s2.wq = nullptr;
    x3_linear(xn + (size_t)r0 * D, false, D, std::min(64, NLG - r0), head, lo + (size_t)r0 * ldl, true, ldl, false, s2, st);
  }
  if (world > 1) {
    if (ncclAllGather(ltmp + (size_t)rank * NLG * Vl, ltmp, (size_t)NLG * Vl, ncclFloat32, (ncclComm_t)nccl, st) !=
        ncclSuccess)
      DIE("ncclAllGather");
    for (int r = 0; r < world; r++)
      CK(cudaMemcpy2DAsync(logits + (size_t)r * Vl, (size_t)VOC * 4, ltmp + (size_t)r * NLG * Vl, (size_t)Vl * 4,
                           (size_t)Vl * 4, NLG, cudaMemcpyDeviceToDevice, st));
  }
  ds_argmax(logits, VOC, NLG, d_argmax, st);
  CK(cudaMemcpyAsync(h_argmax.data(), d_argmax, NLG * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  return NLG;
}

// The KV source's compressor: pool rows and index keys of this step's rows (x = the layer's normed input). DS_CONE runs
// it on every row at the midpoint before the step shrinks to the cone (skip_comp then skips it in attention()).
void DsModel::attn_compress(int l) {
  DsLayer& y = L[l];
  const DsRows R{d_rpos, d_rseq, d_sslot, d_srow0, d_sctx0, d_send};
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
      ds_compress2(ckv, csc, d_lat2, n_lat2, R, S, pend_kv + (size_t)ks * (max_slots + n_snap) * HD,
                   pend_sc + (size_t)ks * (max_slots + n_snap) * HD, y.c_norm, lat, st);
      n = n_lat2;
      rmap = d_lat2;
    }
    if (n) {
      bf16* ik = qi;  // scratch: [n][128]
      lin(lat, false, HD, n, y.i_wk, ik, false, ID);
      ds_rmsnorm(ik, ID, ik, ID, y.i_knorm, n, ID, st);
      ds_rope_store(ik, n, ID, rmap, R, y.ratio, rope_comp, true, ikey[ks], cap[ks], st);
      ds_rope_store(lat, n, HD, rmap, R, y.ratio, rope_comp, true, pool[ks], cap[ks], st);
    }
  }
}

// DS_TOPK_CHECK=1: the GPU's index top-k (and the layer-20 candidate mask) against a host implementation of the Mac
// engine's rule (dsv41 select): score descending, ties to the lower index, -0 as +0; nv <= 512 emits 0..nv-1 in order;
// chosen -inf keys dropped, the rest ascending and front-packed. Candidate blocks (only when blocks > 2048): the block of
// key nv-1 first, then block max descending, ties to the lower block; only blocks with a real max.
void DsModel::topk_check(int l, int cld) {
  CK(cudaStreamSynchronize(st));
  const DsLayer& y = L[l];
  std::vector<float> sc((size_t)M * max_keys);
  std::vector<int> tk((size_t)M * ITOPK);
  std::vector<uint8_t> cm((size_t)M * cld);
  CK(cudaMemcpy(sc.data(), isc, sc.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(tk.data(), topk, tk.size() * 4, cudaMemcpyDeviceToHost));
  if (y.cand_src) CK(cudaMemcpy(cm.data(), cand, cm.size(), cudaMemcpyDeviceToHost));
  auto fold = [](float v) { return v == 0.f ? 0.f : v; };
  long bad_rows = 0, bad_cand = 0;
  for (int r = 0; r < M; r++) {
    const int s = hrseq[r], send = hsctx0[s] + hsrow0[s + 1] - hsrow0[s];
    const int n = send / y.ratio, nv = (hrpos[r] + 1) / y.ratio;
    const float* rs = sc.data() + (size_t)r * max_keys;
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
    if (memcmp(want.data(), tk.data() + (size_t)r * ITOPK, ITOPK * 4)) bad_rows++;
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
      if (memcmp(w.data(), cm.data() + (size_t)r * cld, cld)) bad_cand++;
    }
  }
  fprintf(stderr, "ds: DS_TOPK_CHECK layer %d: %d rows, top-k mismatches %ld%s\n", l, M, bad_rows,
          y.cand_src ? (", candidate-mask mismatches " + std::to_string(bad_cand)).c_str() : "");
}

void DsModel::attention(int l) {
  DsLayer& y = L[l];
  const DsRows R{d_rpos, d_rseq, d_sslot, d_srow0, d_sctx0, d_send};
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
    const int cld = max_keys / CBS + 1;
    ds_iscore(qi, iw, ikey[y.kvslot], cap[y.kvslot], R, y.ratio, y.use_cand ? cand : nullptr, cld, isc, max_keys, M,
              max_send / y.ratio + 1, st);
    if (y.cand_src) ds_cand(isc, max_keys, R, y.ratio, cand, cld, M, st);
    ds_topk(isc, max_keys, R, y.ratio, topk, M, st);
    static const bool tcheck = env_int("DS_TOPK_CHECK", 0) != 0;
    if (tcheck && M <= 64) topk_check(l, cld);  // decode-sized steps (a host sort per row)
  }
  bf16* ring_l = ring + (size_t)l * (max_slots + n_snap) * WIN * HD;
  ds_attn(q, kvw, ring_l, y.ratio ? pool[y.kvslot] : nullptr, y.ratio ? cap[y.kvslot] : 0, y.ratio ? topk : nullptr,
          y.sink, R, table, Hl, max_slots, o, M, st);
  ds_ring_store(kvw, ring_l, R, M, st);
  for (int gi = 0; gi < OGl; gi++) {
    X3W v = y.wo_a;
    v.tr += v.tr_stride() * gi;
    v.suh += (size_t)gi * v.K;
    v.svh += (size_t)gi * v.N;
    v.E = 1;
    lin(o + (size_t)gi * (H / OG) * HD, false, Hl * HD, M, v, oa + (size_t)gi * OL, false, OGl * OL);
  }
  lin(oa, false, OGl * OL, M, y.wo_b, att, true, D);
  allreduce(att, (size_t)M * D);
}

void DsModel::moe(int l) {
  DsLayer& y = L[l];
  const int P = M * TOPK;
  float* rw = wts;
  float* pw = wts + (size_t)rows_cap * TOPK;
  int* pos_of = sel + (size_t)rows_cap * TOPK;
  ds_gemv_f16(x, D, y.gate_w, rlog, M, NE, D, st);
  ds_route(rlog, y.gate_b, sel, rw, M, st);
  ds_moe_group(sel, rw, M, cnt, offs, pair_row, pair_e, pw, pos_of, jobs, njobs, st);
  // shared expert -> ffn (fp32; rounded to bf16 like the reference when nothing is split)
  lin(x, false, D, M, y.s_w1, g, false, Il);
  lin(x, false, D, M, y.s_w3, u, false, Il);
  ds_swiglu(g, u, nullptr, act, M, Il, st);
  lin(act, false, Il, M, y.s_w2, ffn, true, D);
  if (world == 1) ds_round_bf16(ffn, (size_t)M * D, st);
  // routed experts, grouped by expert
  const int njmax = std::min(NE, P);
  auto grouped = [&](const X3W& w, const void* in, int ldin, half* xh, void* out, bool of32, int ldo) {
    x3_had_in(in, false, ldin, P, w, xh, st, in == x ? pair_row : nullptr, pair_e);
    int ks = 1;
    if (P <= 96) {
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
  grouped(y.e_w1, x, D, xh1, g, false, Il);
  grouped(y.e_w3, x, D, xh3, u, false, Il);
  ds_swiglu(g, u, pw, act, P, Il, st);
  grouped(y.e_w2, act, Il, xh1, ye, true, D);
  ds_moe_combine(ye, pos_of, ffn, M, world == 1, st);
  allreduce(ffn, (size_t)M * D);
}

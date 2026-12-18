// tier_io.h: bounded-memory streaming between device buffers and a snapshot-tier file (fn-tier, 17 Dec 2026).
// A snapshot of a 190k-token prompt is hundreds of MiB; staging the whole blob in host memory (plus its dirty page
// cache) took a unified-memory DGX Spark below its free-memory floor (production DeepSeek, 17 Dec 02:09Z). TierIO moves
// it through ONE pinned buffer of TIER_BUF_MB (32) allocated at start, writing / reading in buffer-sized chunks; each
// written chunk is flushed to disk (sync_file_range) and dropped from the page cache (POSIX_FADV_DONTNEED) before the
// next, so extra host memory stays at the buffer size whatever the snapshot's size.
//   TierIO io; io.init(st);                         once
//   io.open_write(path_tmp, hdr, hdr_n)  -> io.dev_out(ptr, n) ... -> io.close_write()   (false on any I/O error)
//   io.open_read(path, skip)             -> io.dev_in(ptr, n) ...  -> io.close_read()    (false on short read)
// Reads go TIER_READ_DEPTH (4) chunks ahead in parallel with O_DIRECT (TIER_DIRECT=0: buffered).
#pragma once
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <vector>
#include <sys/stat.h>

struct TierIO {
  uint8_t* buf = nullptr;  // pinned
  size_t cap = 0, fill = 0, pos = 0, end = 0;
  off_t flushed = 0, off = 0;
  int fd = -1;
  bool ok = true;
  cudaStream_t st = nullptr;

  void init(cudaStream_t s) {
    st = s;
    if (buf) return;
    const char* e = getenv("TIER_BUF_MB");
    cap = (size_t)std::max(1, e ? atoi(e) : 32) << 20;
    if (cudaMallocHost(&buf, cap) != cudaSuccess) {
      fprintf(stderr, "tier: cannot allocate a %zu MiB pinned staging buffer\n", cap >> 20);
      buf = nullptr, cap = 0;
    }
  }
  static bool write_all(int fd, const uint8_t* p, size_t n) {
    while (n) {
      ssize_t w = ::write(fd, p, n);
      if (w <= 0) return false;
      p += w, n -= (size_t)w;
    }
    return true;
  }
  // push the buffer to disk, then flush and drop that range from the page cache
  void drain() {
    if (!fill) return;
    cudaStreamSynchronize(st);
    if (ok) ok = write_all(fd, buf, fill);
    off += (off_t)fill;
    fill = 0;
    if (ok) {
#ifdef SYNC_FILE_RANGE_WRITE
      sync_file_range(fd, flushed, off - flushed, SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
#else
      fdatasync(fd);
#endif
      posix_fadvise(fd, flushed, off - flushed, POSIX_FADV_DONTNEED);
      flushed = off;
    }
  }
  bool open_write(const char* path, const void* head, size_t head_n) {
    fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
    ok = fd >= 0 && buf;
    fill = 0, off = flushed = 0;
    if (ok) ok = write_all(fd, (const uint8_t*)head, head_n), off = (off_t)head_n;
    return ok;
  }
  void host_out(const void* p, size_t n) {  // small host data (headers, token ids) in stream order
    const uint8_t* s = (const uint8_t*)p;
    while (ok && n) {
      size_t t = std::min(n, cap - fill);
      cudaStreamSynchronize(st);  // the buffer may hold pending device copies
      memcpy(buf + fill, s, t);
      fill += t, s += t, n -= t;
      if (fill == cap) drain();
    }
  }
  void dev_out(const void* dev, size_t n) {
    const uint8_t* s = (const uint8_t*)dev;
    while (ok && n) {
      size_t t = std::min(n, cap - fill);
      if (cudaMemcpyAsync(buf + fill, s, t, cudaMemcpyDeviceToHost, st) != cudaSuccess) ok = false;
      fill += t, s += t, n -= t;
      if (fill == cap) drain();
    }
  }
  bool close_write() {
    drain();
    if (fd >= 0) {
      if (ok) ok = fdatasync(fd) == 0;
      posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      ::close(fd);
      fd = -1;
    }
    return ok;
  }
  // ---- read side: TIER_READ_DEPTH (4) chunks of TIER_BUF_MB read ahead in parallel (pread, O_DIRECT when the file
  // system takes it), so a restore runs at the device's speed instead of one buffered reader's (~1.6 GB/s on a GB10,
  // a 203k Qwen4 snapshot in 3.2 s, 17 Dec). Extra host memory: depth x buffer, pinned, allocated on the first read.
  int depth = 0, rfd = -1;
  bool direct = false;
  std::vector<uint8_t*> rbuf;
  std::vector<std::future<ssize_t>> rjob;
  std::vector<long> rchunk;  // chunk index held (or being read) by each slot, -1 none
  off_t fsize = 0, cur = 0;  // cur: absolute file offset of the next byte the consumer takes
  long have = -1;            // chunk the consumer is in (its slot's read has completed), -1 none
  ssize_t have_n = 0;
  void read_init() {
    if (depth) return;
    const char* e = getenv("TIER_READ_DEPTH");
    depth = std::max(1, e ? atoi(e) : 4);
    for (int k = 0; k < depth; k++) {
      uint8_t* b = nullptr;
      if (cudaMallocHost(&b, cap) != cudaSuccess) {
        fprintf(stderr, "tier: cannot allocate read buffer %d (%zu MiB pinned)\n", k, cap >> 20);
        b = nullptr;
      }
      rbuf.push_back(b);
    }
    rjob.resize(depth), rchunk.assign(depth, -1);
  }
  void issue(long c) {  // start reading chunk c into its slot
    const int k = (int)(c % depth);
    rchunk[k] = c;
    const off_t o = (off_t)c * (off_t)cap;
    const size_t n = (size_t)std::min<off_t>((off_t)cap, fsize - o);
    const size_t na = direct ? (n + 4095) / 4096 * 4096 : n;  // O_DIRECT: whole blocks (a short read at EOF is fine)
    uint8_t* b = rbuf[k];
    int fd_ = rfd;
    rjob[k] = std::async(std::launch::async, [fd_, b, na, o, n]() -> ssize_t {
      size_t got = 0;
      while (got < na) {
        ssize_t r = ::pread(fd_, b + got, na - got, o + (off_t)got);
        if (r < 0) return -1;
        if (r == 0) break;
        got += (size_t)r;
      }
      return (ssize_t)std::min(got, n);
    });
  }
  bool open_read(const char* path, off_t skip) {
    read_init();
    ok = buf != nullptr;
    for (auto* b : rbuf) ok = ok && b;
    direct = getenv("TIER_DIRECT") ? atoi(getenv("TIER_DIRECT")) != 0 : true;
    rfd = direct ? ::open(path, O_RDONLY | O_DIRECT) : -1;
    if (rfd < 0) direct = false, rfd = ::open(path, O_RDONLY);
    struct stat sb;
    ok = ok && rfd >= 0 && fstat(rfd, &sb) == 0;
    fsize = ok ? sb.st_size : 0;
    cur = skip, have = -1, have_n = 0;
    rchunk.assign(depth, -1);
    if (ok)
      for (long c = skip / (off_t)cap; c < skip / (off_t)cap + depth && (off_t)c * (off_t)cap < fsize; c++) issue(c);
    return ok;
  }
  // make the chunk holding `cur` current; returns its slot's buffer and the bytes available from cur
  const uint8_t* at(size_t& avail) {
    const long c = (long)(cur / (off_t)cap);
    if (c != have) {
      if (have >= 0) {  // leaving chunk `have`: its slot is free once the stream has consumed it
        cudaStreamSynchronize(st);
        const long nxt = have + depth;
        if ((off_t)nxt * (off_t)cap < fsize) issue(nxt);
      }
      const int k = (int)(c % depth);
      if (rchunk[k] != c) {  // not in flight (a seek past the window): read it now
        if (rjob[k].valid()) rjob[k].wait();
        issue(c);
      }
      have_n = rjob[k].get();
      have = c;
      if (have_n <= 0) {
        ok = false;
        avail = 0;
        return nullptr;
      }
    }
    const size_t in = (size_t)(cur - (off_t)c * (off_t)cap);
    if ((ssize_t)in >= have_n) {
      ok = false;
      avail = 0;
      return nullptr;
    }
    avail = (size_t)have_n - in;
    return rbuf[(int)(c % depth)] + in;
  }
  void host_in(void* p, size_t n) {
    uint8_t* d = (uint8_t*)p;
    while (ok && n) {
      size_t a = 0;
      const uint8_t* src = at(a);
      if (!ok) break;
      size_t t = std::min(n, a);
      memcpy(d, src, t);
      cur += (off_t)t, d += t, n -= t;
    }
  }
  void dev_in(void* dev, size_t n) {
    uint8_t* d = (uint8_t*)dev;
    while (ok && n) {
      size_t a = 0;
      const uint8_t* src = at(a);
      if (!ok) break;
      size_t t = std::min(n, a);
      if (cudaMemcpyAsync(d, src, t, cudaMemcpyHostToDevice, st) != cudaSuccess) ok = false;
      cur += (off_t)t, d += t, n -= t;
    }
  }
  bool close_read() {
    cudaStreamSynchronize(st);
    for (int k = 0; k < depth; k++)
      if (rjob[k].valid()) rjob[k].wait();
    if (rfd >= 0) {
      if (!direct) posix_fadvise(rfd, 0, 0, POSIX_FADV_DONTNEED);
      ::close(rfd), rfd = -1;
    }
    return ok;
  }
};

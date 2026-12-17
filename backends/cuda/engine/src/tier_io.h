// tier_io.h: bounded-memory streaming between device buffers and a snapshot-tier file (fn-tier, 17 Dec 2026).
// A snapshot of a 190k-token prompt is hundreds of MiB; staging the whole blob in host memory (plus its dirty page
// cache) took a unified-memory DGX Spark below its free-memory floor (production DeepSeek, 17 Dec 02:09Z). TierIO moves
// it through ONE pinned buffer of TIER_BUF_MB (32) allocated at start, writing / reading in buffer-sized chunks; each
// written chunk is flushed to disk (sync_file_range) and dropped from the page cache (POSIX_FADV_DONTNEED) before the
// next, so extra host memory stays at the buffer size whatever the snapshot's size.
//   TierIO io; io.init(st);                         once
//   io.open_write(path_tmp, hdr, hdr_n)  -> io.dev_out(ptr, n) ... -> io.close_write()   (false on any I/O error)
//   io.open_read(path, skip)             -> io.dev_in(ptr, n) ...  -> io.close_read()    (false on short read)
#pragma once
#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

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
  bool open_read(const char* path, off_t skip) {
    fd = ::open(path, O_RDONLY);
    ok = fd >= 0 && buf && lseek(fd, skip, SEEK_SET) == skip;
    pos = end = 0;
    off = flushed = skip;
    if (ok) posix_fadvise(fd, skip, 0, POSIX_FADV_SEQUENTIAL);
    return ok;
  }
  void refill() {
    cudaStreamSynchronize(st);  // the previous chunk's host-to-device copies have read the buffer
    if (off > flushed) posix_fadvise(fd, flushed, off - flushed, POSIX_FADV_DONTNEED), flushed = off;
    ssize_t r = ::read(fd, buf, cap);
    if (r <= 0) {
      ok = false;
      return;
    }
    pos = 0, end = (size_t)r, off += r;
  }
  void host_in(void* p, size_t n) {
    uint8_t* d = (uint8_t*)p;
    while (ok && n) {
      if (pos == end) refill();
      if (!ok) break;
      size_t t = std::min(n, end - pos);
      memcpy(d, buf + pos, t);
      pos += t, d += t, n -= t;
    }
  }
  void dev_in(void* dev, size_t n) {
    uint8_t* d = (uint8_t*)dev;
    while (ok && n) {
      if (pos == end) refill();
      if (!ok) break;
      size_t t = std::min(n, end - pos);
      if (cudaMemcpyAsync(d, buf + pos, t, cudaMemcpyHostToDevice, st) != cudaSuccess) ok = false;
      pos += t, d += t, n -= t;
    }
  }
  bool close_read() {
    cudaStreamSynchronize(st);
    if (fd >= 0) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED), ::close(fd), fd = -1;
    return ok;
  }
};

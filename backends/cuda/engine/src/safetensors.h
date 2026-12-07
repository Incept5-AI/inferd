// Minimal safetensors reader: mmap + header parse. Only what we need (dtype, shape, byte range).
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <map>
#include <string>
#include <vector>

#include "common.h"

struct STensor {
  std::string dtype;  // "BF16", "F8_E4M3", "U8", "F32", ...
  std::vector<int64_t> shape;
  const uint8_t* data = nullptr;
  size_t bytes = 0;
  int64_t numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
};

class SafeTensors {
 public:
  std::map<std::string, STensor> t;

  void open(const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) DIE("open %s", path.c_str());
    struct stat st;
    fstat(fd, &st);
    size_t len = st.st_size;
    void* p = mmap(nullptr, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (p == MAP_FAILED) DIE("mmap %s", path.c_str());
    ::close(fd);
    maps_.push_back({p, len});
    const uint8_t* b = (const uint8_t*)p;
    uint64_t hl = *(const uint64_t*)b;
    std::string h((const char*)b + 8, hl);
    const uint8_t* base = b + 8 + hl;
    parse(h, base);
  }

  bool has(const std::string& k) const { return t.count(k) > 0; }
  const STensor& get(const std::string& k) const {
    auto it = t.find(k);
    if (it == t.end()) DIE("missing tensor %s", k.c_str());
    return it->second;
  }

  // Drop page-cache pages for a tensor once uploaded (unified memory: don't hold weights twice).
  void release(const STensor& s) const {
    uintptr_t a = (uintptr_t)s.data & ~(uintptr_t)4095;
    size_t l = ((uintptr_t)s.data + s.bytes) - a;
    madvise((void*)a, l, MADV_DONTNEED);
  }

  ~SafeTensors() {
    for (auto& m : maps_) munmap(m.first, m.second);
  }

 private:
  std::vector<std::pair<void*, size_t>> maps_;

  // Tiny JSON scanner specialised to the safetensors header layout.
  void parse(const std::string& h, const uint8_t* base) {
    size_t i = 0;
    auto ws = [&] {
      while (i < h.size() && isspace((unsigned char)h[i])) i++;
    };
    auto str = [&]() {
      ws();
      if (h[i] != '"') DIE("json: expected string at %zu", i);
      i++;
      std::string s;
      while (h[i] != '"') {
        if (h[i] == '\\') i++;
        s += h[i++];
      }
      i++;
      return s;
    };
    auto num = [&]() {
      ws();
      size_t j = i;
      while (i < h.size() && (isdigit((unsigned char)h[i]) || h[i] == '-')) i++;
      return (int64_t)strtoll(h.c_str() + j, nullptr, 10);
    };
    auto skip_value = [&]() {  // skip an arbitrary JSON value (used for __metadata__)
      ws();
      int depth = 0;
      bool instr = false;
      do {
        char c = h[i];
        if (instr) {
          if (c == '\\') i++;
          else if (c == '"') instr = false;
        } else if (c == '"') instr = true;
        else if (c == '{' || c == '[') depth++;
        else if (c == '}' || c == ']') depth--;
        i++;
      } while (depth > 0 || instr);
    };
    ws();
    i++;  // {
    while (true) {
      ws();
      if (h[i] == '}') break;
      std::string name = str();
      ws();
      i++;  // :
      if (name == "__metadata__") {
        skip_value();
      } else {
        STensor s;
        int64_t o0 = 0, o1 = 0;
        ws();
        i++;  // {
        while (true) {
          ws();
          if (h[i] == '}') {
            i++;
            break;
          }
          std::string key = str();
          ws();
          i++;  // :
          if (key == "dtype") s.dtype = str();
          else if (key == "shape") {
            ws();
            i++;  // [
            ws();
            while (h[i] != ']') {
              s.shape.push_back(num());
              ws();
              if (h[i] == ',') i++;
              ws();
            }
            i++;
          } else if (key == "data_offsets") {
            ws();
            i++;
            o0 = num();
            ws();
            i++;
            o1 = num();
            ws();
            i++;
          } else skip_value();
          ws();
          if (h[i] == ',') i++;
        }
        s.data = base + o0;
        s.bytes = o1 - o0;
        t[name] = s;
      }
      ws();
      if (h[i] == ',') i++;
    }
  }
};

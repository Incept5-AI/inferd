// Adversarial tests for the GGUF reader (src/formats/gguf.h), host-only (gap-gguf lane, 12 Dec 2026; GGUF-THREATS.md
// sections 1 and 6). Builds a small valid GGUF, then:
//   targeted  one malformation per threat-list check (counts, string / array lengths, dims, types, alignment,
//             offsets, overlaps, duplicate keys and names, truncation): each must be REFUSED (exit status 1);
//   truncate  the valid file cut at every header byte: refused, never a crash;
//   random    seeded byte mutations of the header: parsed or refused, never a crash, and every tensor that parses is
//             then read through read_raw_rows / dequant_rows inside its bounds;
//   raw       read_raw_rows out-of-range calls on the valid file: refused.
// Each case runs in a forked child, since the reader exits on a bad file; a child killed by a signal (or by
// ASan / UBSan: build with -fsanitize=address,undefined) fails the test.
//   build/gguf_fuzz_test [-v] [random-cases (default 3000)] [seed (default 12)]
#include <sys/wait.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>
#include "formats/gguf.h"
#include "formats/convert.h"

namespace {
struct W {  // little-endian GGUF writer
  std::vector<uint8_t> b;
  void u8(uint8_t v) { b.push_back(v); }
  void u32(uint32_t v) { for (int i = 0; i < 4; i++) b.push_back((uint8_t)(v >> (8 * i))); }
  void u64(uint64_t v) { for (int i = 0; i < 8; i++) b.push_back((uint8_t)(v >> (8 * i))); }
  void str(const std::string& s) { u64(s.size()); b.insert(b.end(), s.begin(), s.end()); }
};
struct Spec {  // the knobs a targeted case turns
  uint32_t magic = 0x46554747u, version = 3;
  int64_t nt_delta = 0;          // added to the true tensor count
  uint64_t nkv_override = 0;     // nonzero: written as the metadata count
  uint64_t strlen_override = 0;  // nonzero: the first key's length field
  uint64_t arr_n_override = 0;   // nonzero: the array's element count
  uint32_t arr_type = 4;         // element type of the metadata array
  uint32_t align = 32;
  bool align_as_string = false;
  bool dup_key = false, dup_tensor = false;
  uint32_t ndims0 = 1;           // dims of tensor 0 (F32 [64])
  uint64_t dim1 = 0;             // nonzero: tensor 1's ne[0]
  bool zero_dim = false;         // tensor 1's ne[0] written as 0
  uint32_t type1 = formats::gguf::Q4_K;
  int64_t off_delta2 = 0;        // added to tensor 2's offset
  uint32_t value_type = 4;       // the u32 metadata value's type tag
  size_t trailing = 0;           // bytes cut from the end of the file
};
// Tensors: t0 F32 [64]; t1 Q4_K [2 rows x 256]; t2 Q8_0 [4 rows x 32]; data aligned per `align`.
std::vector<uint8_t> build(const Spec& s) {
  W w;
  w.u32(s.magic);
  w.u32(s.version);
  const int nt = 3 + (s.dup_tensor ? 1 : 0);
  w.u64((uint64_t)(nt + s.nt_delta));
  const uint64_t nkv = 4 + (s.dup_key ? 1 : 0);
  w.u64(s.nkv_override ? s.nkv_override : nkv);
  // kv 0: general.architecture = "fuzz"
  if (s.strlen_override) { w.u64(s.strlen_override); const std::string k = "general.architecture"; w.b.insert(w.b.end(), k.begin(), k.end()); }
  else w.str("general.architecture");
  w.u32(8);
  w.str("fuzz");
  // kv 1: general.alignment (u32 or a string)
  w.str("general.alignment");
  if (s.align_as_string) { w.u32(8); w.str("32"); }
  else { w.u32(4); w.u32(s.align); }
  // kv 2: an array of u32
  w.str("fuzz.list");
  w.u32(9);
  w.u32(s.arr_type);
  w.u64(s.arr_n_override ? s.arr_n_override : 3);
  for (int i = 0; i < 3; i++) w.u32(7 + i);
  // kv 3: a u32 (type tag as given)
  w.str("fuzz.count");
  w.u32(s.value_type);
  w.u32(5);
  if (s.dup_key) { w.str("fuzz.count"); w.u32(4); w.u32(6); }
  const uint64_t A = s.align ? s.align : 32;
  auto up = [&](uint64_t x) { return (x + A - 1) / A * A; };
  const uint64_t b0 = 64 * 4, b1 = 2 * 144, b2 = 4 * 34;
  const uint64_t o0 = 0, o1 = up(o0 + b0), o2 = up(o1 + b1), end = up(o2 + b2);
  auto tensor = [&](const std::string& n, std::vector<uint64_t> ne, uint32_t ty, uint64_t off) {
    w.str(n);
    w.u32((uint32_t)ne.size());
    for (auto d : ne) w.u64(d);
    w.u32(ty);
    w.u64(off);
  };
  {
    std::vector<uint64_t> ne0 = {64};
    for (uint32_t i = 1; i < s.ndims0; i++) ne0.push_back(1);
    if (s.ndims0 == 0) ne0.clear();
    w.str("t0");
    w.u32(s.ndims0);
    for (auto d : ne0) w.u64(d);
    w.u32(formats::gguf::F32);
    w.u64(o0);
  }
  tensor("t1", {s.zero_dim ? 0 : s.dim1 ? s.dim1 : 256, 2}, s.type1, o1);
  tensor("t2", {32, 4}, formats::gguf::Q8_0, (uint64_t)((int64_t)o2 + s.off_delta2));
  if (s.dup_tensor) tensor("t2", {32, 4}, formats::gguf::Q8_0, o2);
  while (w.b.size() % A) w.u8(0);
  const size_t d0 = w.b.size();
  w.b.resize(d0 + end, 0);
  uint32_t h = 0x9E3779B9u;  // deterministic data: valid f16 scales, arbitrary quants
  for (size_t i = d0; i < w.b.size(); i++) { h ^= h << 13; h ^= h >> 17; h ^= h << 5; w.b[i] = (uint8_t)h; }
  auto f16 = [&](size_t at) { w.b[at] = 0x00; w.b[at + 1] = 0x3c; };  // 1.0
  for (int r = 0; r < 2; r++) { f16(d0 + o1 + r * 144); f16(d0 + o1 + r * 144 + 2); }
  for (int r = 0; r < 4; r++) f16(d0 + o2 + r * 34);
  for (int i = 0; i < 64; i++) { const float v = (float)i; memcpy(&w.b[d0 + o0 + 4 * i], &v, 4); }
  if (s.trailing) w.b.resize(w.b.size() - std::min(s.trailing, w.b.size()));
  return w.b;
}
std::string tmpdir;
bool verbose = false;  // -v: the children's refusal messages on stderr
std::string put(const std::vector<uint8_t>& b, const std::string& name) {
  const std::string p = tmpdir + "/" + name + ".gguf";
  FILE* f = fopen(p.c_str(), "wb");
  if (!f || fwrite(b.data(), 1, b.size(), f) != b.size()) { perror(p.c_str()); exit(2); }
  fclose(f);
  return p;
}
// Parse, then read every tensor's raw rows and (when the type is supported) its dequantised rows.
void exercise(const std::string& path) {
  formats::GgufSource g(path);
  for (auto& [k, ti] : g.t) {
    const size_t rb = g.row_bytes(k);
    const int64_t rows = g.rows_of(k);
    std::vector<uint8_t> raw((size_t)rows * rb + 1);
    g.read_raw_rows(k, 0, rows, raw.data(), raw.size());
    if (formats::gguf::type_info(g.gtype.at(k)).supported) (void)g.dequant_rows(k);
  }
}
// 0: child exited 0; 1: exited 1 (refused); -1: anything else (crash, signal, other status)
int run_child(const std::function<void()>& fn) {
  fflush(stdout);
  fflush(stderr);
  const pid_t pid = fork();
  if (pid == 0) {
    if (!verbose) freopen("/dev/null", "w", stderr);
    fn();
    _exit(0);
  }
  int st = 0;
  waitpid(pid, &st, 0);
  if (WIFEXITED(st) && (WEXITSTATUS(st) == 0 || WEXITSTATUS(st) == 1)) return WEXITSTATUS(st);
  return -1;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "-v") { verbose = true; argc--; argv++; }
  const int ncases = argc > 1 ? atoi(argv[1]) : 3000;
  const uint32_t seed = argc > 2 ? (uint32_t)atoi(argv[2]) : 12;
  char tpl[] = "/tmp/gguf_fuzz_XXXXXX";
  if (!mkdtemp(tpl)) { perror("mkdtemp"); return 2; }
  tmpdir = tpl;
  int fails = 0;
  // the valid file parses and reads
  const std::vector<uint8_t> good = build(Spec{});
  const std::string gp = put(good, "good");
  if (run_child([&] { exercise(gp); }) != 0) { printf("FAIL valid file not accepted\n"); fails++; }
  {  // values: raw blocks are the bytes as stored; Q8_0 row 0 dequantises to q * 1.0
    formats::GgufSource g(gp);
    std::vector<uint8_t> raw(4 * 34);
    g.read_raw_rows("t2", 0, 4, raw.data(), raw.size());
    auto f = g.dequant_rows("t2", 0, 1);
    for (int i = 0; i < 32; i++)
      if (f[i] != (float)(int8_t)raw[2 + i]) { printf("FAIL Q8_0 value %d\n", i); fails++; break; }
  }
  // targeted malformations: each must be refused
  struct Case { const char* what; std::function<void(Spec&)> f; };
  const uint64_t big = ~0ull;
  std::vector<Case> cases = {
      {"bad magic", [](Spec& s) { s.magic = 0x12345678u; }},
      {"version 1", [](Spec& s) { s.version = 1; }},
      {"version 99", [](Spec& s) { s.version = 99; }},
      {"tensor count + 1", [](Spec& s) { s.nt_delta = 1; }},
      {"tensor count 2^63", [](Spec& s) { s.nt_delta = (int64_t)1 << 62; }},
      {"metadata count 2^64-1", [&](Spec& s) { s.nkv_override = big; }},
      {"metadata count + 1", [](Spec& s) { s.nkv_override = 5; }},
      {"key length 2^64-1 (+1 wraps)", [&](Spec& s) { s.strlen_override = big; }},
      {"key length 1 GiB", [](Spec& s) { s.strlen_override = 1ull << 30; }},
      {"array count 2^62 (x size wraps)", [](Spec& s) { s.arr_n_override = 1ull << 62; }},
      {"array count 2^32", [](Spec& s) { s.arr_n_override = 1ull << 32; }},
      {"array element type 99", [](Spec& s) { s.arr_type = 99; }},
      {"array of arrays (count too large)", [](Spec& s) { s.arr_type = 9; }},
      {"metadata value type 13", [](Spec& s) { s.value_type = 13; }},
      {"alignment 0", [](Spec& s) { s.align = 0; }},
      {"alignment 3", [](Spec& s) { s.align = 3; }},
      {"alignment 2^31", [](Spec& s) { s.align = 1u << 31; }},
      {"alignment as a string", [](Spec& s) { s.align_as_string = true; }},
      {"duplicate metadata key", [](Spec& s) { s.dup_key = true; }},
      {"duplicate tensor name", [](Spec& s) { s.dup_tensor = true; }},
      {"0 dimensions", [](Spec& s) { s.ndims0 = 0; }},
      {"5 dimensions", [](Spec& s) { s.ndims0 = 5; }},
      {"dimension 0", [](Spec& s) { s.zero_dim = true; }},
      {"row not whole blocks", [](Spec& s) { s.dim1 = 255; }},
      {"dimension 2^40 (elements wrap)", [](Spec& s) { s.dim1 = 1ull << 40; }},
      {"unknown ggml type 77", [](Spec& s) { s.type1 = 77; }},
      {"misaligned offset", [](Spec& s) { s.off_delta2 = 2; }},
      {"offset past the end", [](Spec& s) { s.off_delta2 = 1 << 20; }},
      {"offset 2^63 (wraps)", [](Spec& s) { s.off_delta2 = (int64_t)1 << 62; }},
      {"overlapping tensors", [](Spec& s) { s.off_delta2 = -32; }},
      {"data truncated (into the last tensor)", [](Spec& s) { s.trailing = 40; }},
  };
  for (auto& c : cases) {
    Spec s;
    c.f(s);
    std::vector<uint8_t> b = build(s);
    const std::string p = put(b, "t");
    const int r = run_child([&] { exercise(p); });
    if (r != 1) { printf("FAIL targeted '%s': %s\n", c.what, r == 0 ? "accepted" : "crashed"); fails++; }
  }
  printf("targeted: %zu cases\n", cases.size());
  // truncation at every byte of the header (and a few past it)
  size_t hdr = 0;
  {
    formats::GgufSource g(gp);
    hdr = (size_t)g.data_off;
  }
  int trunc_bad = 0;
  for (size_t n = 0; n < hdr + 64 && n < good.size(); n++) {
    const std::string p = put(std::vector<uint8_t>(good.begin(), good.begin() + n), "cut");
    if (run_child([&] { exercise(p); }) != 1) { if (!trunc_bad++) printf("FAIL truncation at %zu not refused\n", n); }
  }
  fails += trunc_bad;
  printf("truncate: %zu cuts, %d not refused\n", std::min(hdr + 64, good.size()), trunc_bad);
  // random header mutations: never a crash
  uint32_t h = seed * 2654435761u + 1;
  auto rnd = [&] { h ^= h << 13; h ^= h >> 17; h ^= h << 5; return h; };
  int crashes = 0, accepted = 0;
  for (int c = 0; c < ncases; c++) {
    std::vector<uint8_t> b = good;
    const int nm = 1 + rnd() % 4;
    for (int i = 0; i < nm; i++) {
      const size_t at = rnd() % hdr;
      switch (rnd() % 4) {
        case 0: b[at] ^= (uint8_t)(1u << (rnd() % 8)); break;
        case 1: b[at] = (uint8_t)rnd(); break;
        case 2: b[at] = 0xff; break;
        default: if (at + 8 <= b.size()) memset(&b[at], rnd() & 1 ? 0xff : 0x00, 8); break;
      }
    }
    const std::string p = put(b, "rnd");
    const int r = run_child([&] { exercise(p); });
    if (r < 0) { if (!crashes++) printf("FAIL random case %d (seed %u) crashed\n", c, seed); }
    accepted += r == 0;
  }
  fails += crashes;
  printf("random: %d cases, %d accepted, %d refused, %d crashed\n", ncases, accepted, ncases - accepted - crashes, crashes);
  // raw-row bounds on the valid file
  struct Raw { const char* what; int64_t r0, nr; size_t cap; };
  const Raw raws[] = {{"r0 past the rows", 5, 1, 1 << 16}, {"nr past the rows", 1, 4, 1 << 16}, {"negative r0", -1, 1, 1 << 16},
                      {"r0 + nr wraps", 2, INT64_MAX, 1 << 16}, {"destination too small", 0, 4, 4 * 34 - 1}};
  for (auto& rc : raws) {
    const int r = run_child([&] {
      formats::GgufSource g(gp);
      std::vector<uint8_t> d(1 << 16);
      g.read_raw_rows("t2", rc.r0, rc.nr, d.data(), rc.cap);
    });
    if (r != 1) { printf("FAIL raw '%s': %s\n", rc.what, r == 0 ? "accepted" : "crashed"); fails++; }
  }
  printf("raw: %zu cases\n", sizeof raws / sizeof raws[0]);
  std::string rm = "rm -rf " + tmpdir;
  if (system(rm.c_str())) {}
  printf(fails ? "gguf_fuzz_test: FAILED (%d)\n" : "gguf_fuzz_test: ok\n", fails);
  return fails ? 1 : 0;
}

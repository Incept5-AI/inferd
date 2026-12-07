// src/formats/affine.h against mx.quantize (tools/quant_test.py drives it: it writes the bf16 input and MLX's codes,
// scales and biases, then runs this). Host-only.
//   build/quant_test <dir> : reads <dir>/cases.txt ("name rows K bits gs" per line) and <name>.{w,q,s,b}.bin
// Prints one line per case (bytes that differ in codes / scales / biases) and exits 1 on any difference.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "formats/affine.h"

static std::vector<uint8_t> slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) { fprintf(stderr, "cannot read %s\n", p.c_str()); exit(2); }
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), {});
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: quant_test <dir>\n"); return 2; }
  const std::string d = argv[1];
  std::ifstream cs(d + "/cases.txt");
  std::string name;
  long long rows;
  int K, bits, gs, bad = 0, n = 0;
  while (cs >> name >> rows >> K >> bits >> gs) {
    auto w = slurp(d + "/" + name + ".w.bin"), q = slurp(d + "/" + name + ".q.bin"), s = slurp(d + "/" + name + ".s.bin"),
         b = slurp(d + "/" + name + ".b.bin");
    const size_t G = (size_t)rows * (K / gs);
    std::vector<uint8_t> mq((size_t)rows * K * bits / 8);
    std::vector<uint16_t> ms(G), mb(G);
    if (w.size() != (size_t)rows * K * 2 || q.size() != mq.size() || s.size() != G * 2 || b.size() != G * 2) {
      printf("FAIL %-28s sizes w %zu q %zu/%zu s %zu/%zu\n", name.c_str(), w.size(), q.size(), mq.size(), s.size(), G * 2);
      bad++; n++; continue;
    }
    formats::affine_quantize_bf16((const uint16_t*)w.data(), rows, K, bits, gs, mq.data(), ms.data(), mb.data());
    size_t dq = 0, dsc = 0, db = 0, first = SIZE_MAX;
    for (size_t i = 0; i < mq.size(); i++) if (mq[i] != q[i]) { dq++; if (first == SIZE_MAX) first = i; }
    for (size_t i = 0; i < G; i++) { dsc += ms[i] != ((uint16_t*)s.data())[i]; db += mb[i] != ((uint16_t*)b.data())[i]; }
    const bool ok = !dq && !dsc && !db;
    bad += !ok; n++;
    printf("%s %-28s [%lld x %d] %d-bit g%d: codes %zu, scales %zu, biases %zu differ", ok ? "ok  " : "FAIL", name.c_str(), rows, K,
           bits, gs, dq, dsc, db);
    if (dq) printf(" (first code byte %zu: ours %02x mlx %02x)", first, mq[first], q[first]);
    printf("\n");
  }
  printf("quant_test: %d/%d cases bit-identical to mx.quantize\n", n - bad, n);
  return bad != 0;
}

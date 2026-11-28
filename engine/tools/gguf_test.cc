// src/formats/gguf.h on a real GGUF file (loaders lane). tools/gguf_test.py compares its dequantisation with gguf-py's.
//   build/gguf_test <file.gguf> list                         one line per tensor: name, ggml type, canonical shape
//   build/gguf_test <file.gguf> dump <name> <rows> <out.f32> first <rows> rows dequantised to fp32
//   build/gguf_test <file.gguf> meta                         the metadata as JSON-ish lines (tokenizer tables left out)
// Build with -ffp-contract=off (build.sh does): the dequantisers must not fuse a multiply into the following add.
#include <cstdio>
#include <string>
#include "formats/gguf.h"
#include "formats/convert.h"

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: gguf_test <file.gguf> list | meta | dump <name> <rows> <out.f32>\n"); return 2; }
  formats::GgufSource g(argv[1]);
  const std::string mode = argv[2];
  if (mode == "list") {
    for (auto& [k, ti] : g.t) {
      std::string sh;
      for (auto d : ti.shape) sh += (sh.empty() ? "" : ",") + std::to_string(d);
      printf("%s %s [%s] %llu\n", k.c_str(), formats::gguf::type_info(g.gtype[k]).name, sh.c_str(), (unsigned long long)g.raw_bytes[k]);
    }
    printf("gguf %u: %zu tensors, alignment %llu, data at %llu, id %s\n", g.version, g.t.size(), (unsigned long long)g.alignment,
           (unsigned long long)g.data_off, g.id().c_str());
    return 0;
  }
  if (mode == "meta") {
    for (auto& [k, v] : g.cfg.o) { std::string s; formats::json_dump(v, s); printf("%s = %s\n", k.c_str(), s.substr(0, 200).c_str()); }
    return 0;
  }
  if (mode == "dump" && argc == 6) {
    const long long rows = atoll(argv[4]);
    auto f = g.dequant_rows(argv[3], 0, rows);
    FILE* o = fopen(argv[5], "wb");
    if (!o || fwrite(f.data(), 4, f.size(), o) != f.size()) { perror(argv[5]); return 1; }
    fclose(o);
    return 0;
  }
  fprintf(stderr, "gguf_test: bad arguments\n");
  return 2;
}

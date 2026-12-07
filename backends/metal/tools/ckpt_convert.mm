// ckpt_convert <model> : write a converted load's conversion cache now (LOAD_CACHE=1), without building the model.
// Opens the checkpoint exactly as the server does (a GGUF file or directory, an HF / bf16 checkpoint with LOAD_QUANT,
// the same knobs), reads every tensor through the ConvertedSource so the cache entry is complete, and prints its path.
// Why: a Mac where the Qwen4 n-gram table stays on the SSD maps it from a file (PleTable::map_tensor), which a
// converted-at-load tensor is not; after this, the server's start is a plain cache hit and the table maps (4 Dec 2026).
//   build/ckpt_convert <file.gguf | gguf dir | model dir>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../src/weights.h"

int main(int argc, char** argv) {
  if (argc != 2) { fprintf(stderr, "usage: ckpt_convert <file.gguf | gguf dir | model dir>\n"); return 2; }
  setenv("LOAD_CACHE", "1", 1);
  Checkpoint ck(argv[1]);
  if (!dynamic_cast<const formats::ConvertedSource*>(ck.src.get())) {
    printf("ckpt_convert: %s\n", ck.summary().empty() ? "nothing to convert (a plain checkpoint, or already a cache hit)" : ck.summary().c_str());
    return 0;
  }
  size_t n = 0, bytes = 0;
  std::vector<uint8_t> buf;
  for (auto& [name, ti] : ck.t) {
    if (name.find("vision_tower.") != std::string::npos) continue;
    buf.resize(ti.nbytes);
    ck.src->read(ti, buf.data());
    n++;
    bytes += ti.nbytes;
    if (n % 200 == 0) fprintf(stderr, "ckpt_convert: %zu tensors, %.1f GiB\n", n, bytes / 1073741824.0);
  }
  ck.finish_load();
  printf("ckpt_convert: %zu tensors (%.1f GiB) read; %s\n", n, bytes / 1073741824.0, ck.summary().c_str());
  return 0;
}

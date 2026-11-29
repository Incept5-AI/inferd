// emb_check <checkpoint dir> <ids.txt> <out.f32> [bf16|q8|q4] [max_rows=16384] [reps=1]
// ids.txt: one sequence per line, token ids separated by spaces (the tokenizer runs in Python: tools/emb_eval.py).
// Writes the L2-normalised embeddings as raw fp32 [n_seqs][hidden]; prints load stats and tokens/s (reps > 1: the
// first rep is a warm-up and is not timed).
#include <chrono>
#include <fstream>
#include <sstream>

#include "../src/emb_model.h"

int main(int argc, char** argv) {
  if (argc < 4) {
    fprintf(stderr, "usage: emb_check <dir> <ids.txt> <out.f32> [bf16|q8|q4] [max_rows] [reps]\n");
    return 1;
  }
  const std::string quant = argc > 4 ? argv[4] : "bf16";
  const int max_rows = argc > 5 ? atoi(argv[5]) : 16384, reps = argc > 6 ? atoi(argv[6]) : 1;
  std::vector<std::vector<int>> seqs;
  std::ifstream f(argv[2]);
  std::string line;
  long ntok = 0;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    std::vector<int> v;
    int t;
    while (ss >> t) v.push_back(t);
    if (!v.empty()) seqs.push_back(v), ntok += (long)v.size();
  }
  EmbModel m;
  m.load(argv[1], quant, max_rows);
  std::vector<float> out;
  double best = 1e30;
  for (int r = 0; r < std::max(reps, 1); r++) {
    auto t0 = std::chrono::steady_clock::now();
    m.embed(seqs, out);
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (reps == 1 || r > 0) best = std::min(best, s);
  }
  FILE* o = fopen(argv[3], "wb");
  fwrite(out.data(), 4, out.size(), o);
  fclose(o);
  printf("emb_check: %zu seqs, %ld tokens, quant %s, hidden %d: %.3f s, %.0f tokens/s, %.1f seqs/s (weights %.2f GB)\n",
         seqs.size(), ntok, quant.c_str(), m.hidden, best, ntok / best, seqs.size() / best, m.weight_bytes / 1e9);
  return 0;
}

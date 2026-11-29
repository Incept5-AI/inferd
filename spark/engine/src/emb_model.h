// Text embedding models (2026-11-26): Qwen3 dense decoders used as embedders (Qwen3-Embedding-0.6B / 4B / 8B, the text
// tower of Qwen3-VL-Embedding-2B). Prefill only: no KV cache, no decode, no drafter. A batch of token sequences goes
// through the layers as one ragged step (rows of all sequences back to back, causal attention within each sequence),
// then the last token of each sequence is pooled (final RMSNorm, L2 normalisation) as sentence-transformers does with
// `pooling_mode_lasttoken`. Matryoshka truncation (first d dims, renormalised) is left to the caller.
//
// Weights come from the bf16 checkpoint; the linear layers can be quantized at load:
//   bf16 - as stored (CUTLASS bf16 GEMM)
//   q8   - FP8 e4m3, one scale per output channel; activations FP8 per token (W8A8, gemm_fp8)
//   q4   - NVFP4 (e2m1 + e4m3 per 16 + a per-tensor global scale); activations NVFP4 with a per-call dynamic global
//          scale (W4A4, gemm_fp4)
// Embedding table, norms stay bf16 / fp32. Residual stream fp32.
#pragma once
#include <string>
#include <vector>

#include "common.h"
#include "gemm.h"

struct STensor;

struct EmbLinear {
  int N = 0, K = 0;
  int mode = 0;            // 0 bf16, 1 fp8, 2 nvfp4
  bf16* w = nullptr;       // bf16 [N, K]
  Fp8W f8;
  Fp4W f4;
  size_t bytes = 0;        // device bytes of the weight (+ scales)
};

struct EmbLayer {
  bf16 *ln1 = nullptr, *ln2 = nullptr, *qn = nullptr, *kn = nullptr;
  EmbLinear qkv, o, gu, down;
};

class EmbModel {
 public:
  // dir: checkpoint directory (config.json + *.safetensors). quant: "bf16" | "q8" | "q4".
  void load(const std::string& dir, const std::string& quant, int max_rows);
  // Embed sequences (token ids); out [n_seqs][hidden] fp32, L2-normalised. Sequences longer than max_rows are
  // truncated to max_rows (their last max_rows tokens are NOT kept: the first max_rows are, as truncation does).
  void embed(const std::vector<std::vector<int>>& seqs, std::vector<float>& out);

  int hidden = 0, layers = 0, hq = 0, hkv = 0, hd = 128, inter = 0, vocab = 0, max_pos = 0;
  float theta = 1e6f, eps = 1e-6f;
  size_t weight_bytes = 0, linear_bytes = 0;
  std::string quant;
  cudaStream_t st = nullptr;

 private:
  int max_rows_ = 0;
  bf16* embed_ = nullptr;
  bf16* norm_ = nullptr;
  std::vector<EmbLayer> L;
  // scratch
  bf16* x16_ = nullptr;                   // residual [rows, hidden] bf16 (as the reference)
  bf16 *h_ = nullptr, *big_ = nullptr, *att_ = nullptr, *act_ = nullptr, *y_ = nullptr;
  fp8* q8_ = nullptr;
  float* s8_ = nullptr;
  uint8_t *q4_ = nullptr, *sf4_ = nullptr;
  float* amax_ = nullptr;
  int *d_tok_ = nullptr, *d_pos_ = nullptr, *d_tiles_ = nullptr, *d_last_ = nullptr;
  float* d_out_ = nullptr;
  void linear(const EmbLinear& l, const bf16* x, int M, bf16* out, const bf16* C = nullptr, bool x_is_q8 = false);
  void make_linear(EmbLinear& l, const std::vector<const STensor*>& parts);
};

// Grouped-query attention as data (I1, 22 Nov 2026): the variants one AttnGqa op family must cover, so a model states
// what its attention is instead of owning kernels. Plain C++, no Metal. Inkling 2 Mini is the first model that needs the
// non-RoPE parts: no position rotation, a learned relative-position bias per head, sinks and a sigmoid output gate.
//
// Bias hook contract (what Inkling's kernels do today, kernels/model/inkling.metal ink_attn_nax / ink_attn_split):
//   score(q_row, key) = scale * q.k + bias(head, q_pos - k_pos), with bias = rel[q_row, head, :] . projT[q_pos - k_pos, :]
//   (Dr-wide per-row relative features against a [rel_extent][Dr] f32 table; 0 past rel_extent), computed in f32 by an
//   fma over staged rows; sinks: one learned logit per head that starts the online softmax (it takes mass, adds no value);
//   gate: out *= sigmoid(gate_logit[row, head]) at the store. Split boundaries depend only on the row's own position
//   (batch invariance), and P stays f32 (or HiLo P on NAX tiles) under `exact`.
#pragma once
#include <cstdint>
#include <string>

namespace core {

enum class PosKind : uint8_t { RoPE, MRoPE, None };
enum class BiasKind : uint8_t { None, RelPerHead };  // RelPerHead: Dr features per row x a [extent][Dr] table
enum class PPrec : uint8_t { F32, HiLo, BF16 };      // the precision of P in P.V (02 §1.3; `exact` = F32 or HiLo)

struct AttnGqaSpec {
  int H = 0, Hkv = 0, Dh = 0;
  PosKind pos = PosKind::RoPE;
  int window = 0;                    // 0: global; else sliding (keys q_pos - window < k_pos <= q_pos)
  BiasKind bias = BiasKind::None;
  int bias_dim = 0, bias_extent = 0; // RelPerHead: Dr, rel_extent
  bool sinks = false, out_gate = false;
  PPrec p = PPrec::F32;
  std::string describe() const {
    static const char* pk[] = {"rope", "mrope", "nopos"};
    static const char* pp[] = {"P f32", "P hilo", "P bf16"};
    std::string o = "gqa " + std::to_string(H) + "/" + std::to_string(Hkv) + "x" + std::to_string(Dh) + " " + pk[(int)pos];
    if (window) o += " window " + std::to_string(window);
    if (bias == BiasKind::RelPerHead) o += " relbias " + std::to_string(bias_dim) + "x" + std::to_string(bias_extent);
    if (sinks) o += " sinks";
    if (out_gate) o += " gate";
    return o + " " + pp[(int)p];
  }
};

}  // namespace core

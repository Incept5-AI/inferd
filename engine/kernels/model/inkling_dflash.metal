// Inkling 2 Mini's DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2, lane inkdf2, 29 Nov 2026): the few kernels the
// 27B DFlash2 path takes from core.metal, in bf16 for Inkling's metallib (src/models/inkling/dflash.h). The drafter's
// layers themselves run on spec.metal's kernels (dyn_conv, draft_qk, draft_attn*, row_top16*, draft_select), linked
// into inkling.metallib unchanged. Drafts only: the target's bits are unaffected.
#include <metal_stdlib>
using namespace metal;

struct InkDfRow { int D; float eps; };

inline float df_sum256(float v, threadgroup float* red, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = lane < 8 ? red[lane] : 0.f;
  t = simd_sum(t);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// Block rows: the token table's row through its norm (embed_norm), as the target's first application reads it
// (Splash: draftEmbeddingNorm), written bf16. tok[r]: the anchor or the mask id 200056. grid (rows), 256 threads.
kernel void ink_df_embed(device const int* tok [[buffer(0)]], device const bfloat* E [[buffer(1)]],
                         device const bfloat* w [[buffer(2)]], device bfloat* X [[buffer(3)]],
                         constant InkDfRow& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  device const bfloat* e = E + (size_t)tok[r] * a.D;
  float ss = 0;
  for (int d = tid; d < a.D; d += 256) { const float v = float(e[d]); ss = fma(v, v, ss); }
  const float rs = precise::rsqrt(df_sum256(ss, red, lane, sg) / a.D + a.eps);
  for (int d = tid; d < a.D; d += 256) X[(size_t)r * a.D + d] = bfloat(float(w[d]) * (float(e[d]) * rs));
}

// RMS norm, bf16 in and out (the drafter's input / post-attention / hidden / final norms). grid (rows), 256 threads.
kernel void ink_df_rmsnorm(device const bfloat* X [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                           device bfloat* Y [[buffer(2)]], constant InkDfRow& a [[buffer(3)]],
                           uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  device const bfloat* x = X + (size_t)r * a.D;
  float ss = 0;
  for (int d = tid; d < a.D; d += 256) { const float v = float(x[d]); ss = fma(v, v, ss); }
  const float rs = precise::rsqrt(df_sum256(ss, red, lane, sg) / a.D + a.eps);
  for (int d = tid; d < a.D; d += 256) Y[(size_t)r * a.D + d] = bfloat(float(w[d]) * (float(x[d]) * rs));
}

// h = silu(gate) * up over gu rows [gate I | up I] (core.metal silu_mul's arithmetic). grid (I, rows).
kernel void ink_df_silu_mul(device const bfloat* gu [[buffer(0)]], device bfloat* h [[buffer(1)]],
                            constant int& I [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int i = gid.x, b = gid.y;
  if (i >= I) return;
  const float g = gu[(size_t)b * 2 * I + i], u = gu[(size_t)b * 2 * I + I + i];
  h[(size_t)b * I + i] = bfloat(float(bfloat(g / (1.f + exp(-g)))) * u);
}

// INK_DVOCAB: candidates scored on the compacted head are indices into its id list; map them to token ids before the
// selector reads its codebooks by id. grid (n).
kernel void ink_df_map(device int* cand [[buffer(0)]], device const int* dmap [[buffer(1)]], constant int& n [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
  if ((int)i < n) cand[i] = dmap[cand[i]];
}

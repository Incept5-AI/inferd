// StepPipeline kernels (refactor X1): the greedy pick of an output row on the GPU, and a step's first tokens read from
// the previous step's picks. Integer code only: no result here depends on floating-point flags. Built exact.
#include <metal_stdlib>
using namespace metal;

// The host's greedy rule (core/sampling.h sample(): `v > best` from -inf, index 0 first) as an integer order on the
// bf16 bit patterns, so the pick equals the host's for every input: +0 and -0 compare equal, a NaN or -inf never
// replaces the running best (-inf from index 0), and equal values keep the lowest index.
static inline int pick_key(ushort u) {
  const int mag = u & 0x7fff;
  if (mag > 0x7f80) return -0x7f80;  // NaN: never greater than the initial -inf
  return (u & 0x8000) ? -mag : mag;  // -inf = -0x7f80, the initial best
}

// pick[r] = the host argmax of logits row r (bf16 [R, V]). One threadgroup of 1024 per row.
kernel void row_pick(device const ushort* logits [[buffer(0)]],
                     device int* pick [[buffer(1)]],
                     constant int& V [[buffer(2)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup int bv[32];
  threadgroup int bi[32];
  device const ushort* l = logits + (size_t)row * V;
  int best = -0x7f80;
  int idx = 0;
  for (int i = tid; i < V; i += 1024) {
    const int v = pick_key(l[i]);
    if (v > best) { best = v; idx = i; }
  }
  for (ushort o = 16; o > 0; o /= 2) {
    const int ov = simd_shuffle_down(best, o);
    const int oi = simd_shuffle_down(idx, o);
    if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
  }
  if (lane == 0) { bv[sg] = best; bi[sg] = idx; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    best = bv[lane];
    idx = bi[lane];
    for (ushort o = 16; o > 0; o /= 2) {
      const int ov = simd_shuffle_down(best, o);
      const int oi = simd_shuffle_down(idx, o);
      if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (lane == 0) pick[row] = idx;
  }
}

// tok[seq_start[s]] = prev[feed[s]] for every sequence s with feed[s] >= 0: the sequence's first row takes the token
// the previous step picked (output row feed[s] of that step). grid (S).
kernel void tok_feed(device int* tok [[buffer(0)]],
                     device const int* seq_start [[buffer(1)]],
                     device const int* feed [[buffer(2)]],
                     device const int* prev [[buffer(3)]],
                     constant int& S [[buffer(4)]],
                     uint s [[thread_position_in_grid]]) {
  if ((int)s >= S) return;
  const int f = feed[s];
  if (f >= 0) tok[seq_start[s]] = prev[f];
}

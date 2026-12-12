// ple_conv_pf (gap-prefill, 12 Dec 2026; PLE_CONV_PF): Qwen4's per-layer n-gram embedding convolution for prompt-sized
// steps, one thread per (channel, row) instead of ple_conv's one thread per channel walking every row of its sequence
// (kernels/model/qwen4.metal: 8,192 threads in 32 threadgroups for a whole 8,192-row chunk, ~1% of a 4k prefill on
// a Mac Studio). The causal dilated conv reads only inputs (the normed rows and the slot's history of the last
// (K - 1) * D inputs), never its own outputs, so every row is independent. Each output is formed by ple_conv's own
// expressions in its order (acc = w[K-1] x, then + w[k] h_k for k = 0..K-2; the bf16 roundings of y, the SiLU and the
// gate; hx += out), from the same bf16 values: the same bits. Own file, so qwen4.air is unchanged.
// ple_conv_pf_state writes a sequence's history after `upto` of its rows (the slot's own after all n rows; MID_SNAP's
// snapshot slot after the point) from the inputs and the old history; it runs after ple_conv_pf, which reads the old.
#include <metal_stdlib>
using namespace metal;

struct PleConvArgs { int C, K, D, verify, ms; };  // as kernels/model/qwen4.metal

// grid (C, T): rows of every sequence of the step (tseq / seq_start), same buffers as ple_conv.
kernel void ple_conv_pf(device const bfloat* normed [[buffer(0)]], device const bfloat* gv [[buffer(1)]],
                        device const bfloat* w [[buffer(2)]], device const bfloat* state [[buffer(3)]],
                        device bfloat* hx [[buffer(4)]], device const int* slot [[buffer(5)]],
                        device const int* seq_start [[buffer(6)]], device const int* tseq [[buffer(7)]],
                        constant PleConvArgs& p [[buffer(8)]], device bfloat* tape [[buffer(9)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int c = gid.x, t = gid.y;
  if (c >= p.C) return;
  const int L = (p.K - 1) * p.D;  // 9 for K 4, D 3
  const int b = tseq[t], r0 = seq_start[b], r = t - r0;
  device const bfloat* st = state + (size_t)slot[b] * L * p.C;
  float wk[8];
  for (int k = 0; k < p.K; k++) wk[k] = w[c * p.K + k];
  const size_t i = (size_t)t * p.C + c;
  const float x = normed[i];
  if (p.verify) tape[i] = bfloat(x);
  // tap k reads input (K - 1 - k) * D steps back; the current input is tap K - 1
  float acc = wk[p.K - 1] * x;
  for (int k = 0; k < p.K - 1; k++) {
    const int q = r - (p.K - 1 - k) * p.D;  // the input's row within the sequence (< 0: the slot's history)
    const float h = q >= 0 ? float(normed[(size_t)(r0 + q) * p.C + c]) : float(st[(size_t)(L + q) * p.C + c]);
    acc += wk[k] * h;
  }
  const float y = float(bfloat(acc));
  const float out = float(bfloat(float(gv[i]) + float(bfloat(y / (1.f + exp(-y))))));
  hx[i] = bfloat(float(hx[i]) + out);
}

// grid (C, S). mode 0: the history after all seq_len[b] rows into the sequence's own slot (not for a speculative
// sequence of a verify step, as ple_conv). mode 1: MID_SNAP, pairs ms[2b] = destination slot (-1: none), ms[2b + 1] =
// rows before the point (1..n), the history there into the destination slot.
struct PlePfState { int C, K, D, verify, mode; };
kernel void ple_conv_pf_state(device const bfloat* normed [[buffer(0)]], device bfloat* state [[buffer(3)]],
                              device const int* slot [[buffer(5)]], device const int* seq_start [[buffer(6)]],
                              device const int* seq_len [[buffer(7)]], constant PlePfState& p [[buffer(8)]],
                              device const int* spec [[buffer(10)]], device const int* ms [[buffer(11)]],
                              uint2 gid [[thread_position_in_grid]]) {
  const int c = gid.x, b = gid.y;
  if (c >= p.C) return;
  const int L = (p.K - 1) * p.D, r0 = seq_start[b], n = seq_len[b];
  int dst = slot[b], upto = n;
  if (p.mode == 1) {
    dst = ms[2 * b];
    upto = ms[2 * b + 1];
    if (dst < 0 || upto < 1 || upto > n) return;
  } else if (p.verify && spec[b]) {
    return;
  }
  device const bfloat* st = state + (size_t)slot[b] * L * p.C;
  bfloat h[16];  // L <= 16
  for (int j = 0; j < L; j++) {
    const int q = upto - L + j;
    h[j] = q >= 0 ? normed[(size_t)(r0 + q) * p.C + c] : st[(size_t)(L + q) * p.C + c];
  }
  device bfloat* sd = state + (size_t)dst * L * p.C;
  for (int j = 0; j < L; j++) sd[(size_t)j * p.C + c] = h[j];
}

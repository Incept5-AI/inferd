// Native FV51MAC1 sub-2-bit trellis MoE kernels for Inkling 2 Mini / Neutrino-2 (Apache-2.0).
// Keeps MoE weights in their original packed container representation on GPU (~3.49 GB across
// all 24 layers instead of 26.4 GB MXFP8), using the 512 KB L2-cached half4 codebook + half4 FMA.
#include <metal_stdlib>
using namespace metal;

static inline uint fv51_fshl(uint a, uint b, uint s) {
  return (a << s) | (b >> (32u - s));
}

// Forward input rotation: x_rot = (Q (x) H_M) (sg * x), where K = 9 * M (M = 256 for gu, 128 for dn).
template <int M>
static inline void fv51_rot_impl(const device bfloat* x, const device float* Q, const device float* sg,
                                 device half* out, uint row, uint tid, threadgroup float* smem) {
  float vals[9];
  const float inv_sqrt_m = (M == 256) ? 0.0625f : 0.0883883476f;  // 1/sqrt(256), 1/sqrt(128)
  const device bfloat* xr = x + (size_t)row * (9 * M);
  for (int b = 0; b < 9; b++) {
    uint idx = (uint)(b * M) + tid;
    smem[tid] = float(xr[idx]) * sg[idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 1; step < (uint)M; step <<= 1) {
      uint partner = tid ^ step;
      float v = smem[tid];
      float p = smem[partner];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      smem[tid] = (tid < partner) ? (v + p) : (p - v);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    vals[b] = smem[tid] * inv_sqrt_m;
  }
  device half* orow = out + (size_t)row * (9 * M);
  for (int b = 0; b < 9; b++) {
    float acc = 0.f;
    for (int j = 0; j < 9; j++) acc = fma(Q[b * 9 + j], vals[j], acc);
    orow[(uint)(b * M) + tid] = half(acc);
  }
}

kernel void fv51_rot2304(const device bfloat* x [[buffer(0)]], const device float* Q [[buffer(1)]],
                         const device float* sg [[buffer(2)]], device half* out [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float smem[256];
  fv51_rot_impl<256>(x, Q, sg, out, tg, tid, smem);
}

kernel void fv51_rot1152(const device bfloat* x [[buffer(0)]], const device float* Q [[buffer(1)]],
                         const device float* sg [[buffer(2)]], device half* out [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float smem[128];
  fv51_rot_impl<128>(x, Q, sg, out, tg, tid, smem);
}

struct Fv51MoeArgs {
  int N;       // 2304
  int I;       // 1152 (used when is_dn == 0)
  int xdiv;    // 8 for gu (pair / 8 = token row), 1 for dn
  int direct;  // 1 when T == 1 (grp buffer holds raw idx[8])
  int is_dn;   // 0 for gu (4 streams, K=2304, interleaved output), 1 for dn (2 streams, K=1152)
};

// Accumulate 16 4-vectors (64 weights) for cnt pairs (1..8) using scalar float accumulators (no register spill).
template <int PM>
static inline void fv51_acc16(const uint idx[16], const device half4* cb64,
                              const device half4* xbase, uint xstride4,
                              const thread int* xrows, int cnt, uint t0,
                              thread float* acc) {
  for (int k = 0; k < 16; k++) {
    float4 w = float4(cb64[idx[k] & 0xFFFFu]);
    uint col4 = t0 + (uint)k;
    for (int c = 0; c < cnt; c++) {
      float4 xv = float4(xbase[(size_t)xrows[c] * xstride4 + col4]);
      acc[c] += dot(w, xv);
    }
  }
}

// Grouped native FV51MAC1 MoE GEMV: grid (N/32, max_groups, 1), threads (32, NSTREAMS, 1).
template <int NSTREAMS, int PM>
static inline void fv51_moe_impl(const device uint8_t* pay, const device half* al,
                                 const device uint4* meta, const device half4* cb64,
                                 const device half* x_rot, const device int* grp,
                                 device bfloat* y, constant Fv51MoeArgs& a,
                                 uint3 tg, uint sg, uint lane,
                                 threadgroup float* red) {
  int e, cnt;
  int pairs[PM];
  int xrows[PM];
  if (a.direct) {
    e = grp[tg.y];
    cnt = 1;
    pairs[0] = (int)tg.y;
    xrows[0] = (int)tg.y / a.xdiv;
  } else {
    const int nu = grp[0];
    if ((int)tg.y >= nu) return;
    const int base = 1 + (int)tg.y * 10;
    e = grp[base];
    cnt = grp[base + 1];
    for (int c = 0; c < cnt; c++) {
      int p = grp[base + 2 + c];
      pairs[c] = p;
      xrows[c] = p / a.xdiv;
    }
  }

  const uint4 em = meta[e];
  const uint r = a.is_dn ? em.y : em.x;
  const uint eoff = a.is_dn ? em.w : em.z;
  const uint step_bytes = 64u * r;
  const uint stream_bytes = 9u * step_bytes;
  const device uint8_t* sbuf = pay + (size_t)eoff + ((size_t)tg.x * (uint)NSTREAMS + sg) * (size_t)stream_bytes;

  const device half4* xbase = (const device half4*)x_rot + (size_t)sg * 144u;
  const uint xstride4 = (uint)(NSTREAMS * 144);

  float acc[PM];
  for (int c = 0; c < PM; c++) acc[c] = 0.f;

  uint idx[16];
  if (r == 4u) {
    const device uint2* s4 = (const device uint2*)sbuf;
    uint prev = s4[8u * 32u + lane].y;
    for (uint step = 0; step < 9u; step++) {
      uint2 v = s4[step * 32u + lane];
      uint w0 = v.x, w1 = v.y;
      idx[0]  = fv51_fshl(prev, w0, 4u);
      idx[1]  = fv51_fshl(prev, w0, 8u);
      idx[2]  = fv51_fshl(prev, w0, 12u);
      idx[3]  = w0 >> 16u;
      idx[4]  = w0 >> 12u;
      idx[5]  = w0 >> 8u;
      idx[6]  = w0 >> 4u;
      idx[7]  = w0;
      idx[8]  = fv51_fshl(w0, w1, 4u);
      idx[9]  = fv51_fshl(w0, w1, 8u);
      idx[10] = fv51_fshl(w0, w1, 12u);
      idx[11] = w1 >> 16u;
      idx[12] = w1 >> 12u;
      idx[13] = w1 >> 8u;
      idx[14] = w1 >> 4u;
      idx[15] = w1;
      prev = w1;
      fv51_acc16<PM>(idx, cb64, xbase, xstride4, xrows, cnt, step * 16u, acc);
    }
  } else if (r == 5u) {
    uint prev = (uint)((const device uint16_t*)(sbuf + 8u * 320u + 256u))[lane];
    for (uint step = 0; step < 9u; step++) {
      const device uint8_t* sb = sbuf + step * 320u;
      uint2 v = ((const device uint2*)sb)[lane];
      uint w0 = v.x, w1 = v.y;
      uint w2 = (uint)((const device uint16_t*)(sb + 256u))[lane];
      idx[0]  = fv51_fshl(prev, w0, 5u);
      idx[1]  = fv51_fshl(prev, w0, 10u);
      idx[2]  = fv51_fshl(prev, w0, 15u);
      idx[3]  = w0 >> 12u;
      idx[4]  = w0 >> 7u;
      idx[5]  = w0 >> 2u;
      idx[6]  = fv51_fshl(w0, w1, 3u);
      idx[7]  = fv51_fshl(w0, w1, 8u);
      idx[8]  = fv51_fshl(w0, w1, 13u);
      idx[9]  = w1 >> 14u;
      idx[10] = w1 >> 9u;
      idx[11] = w1 >> 4u;
      idx[12] = (w1 << 1u) | (w2 >> 15u);
      idx[13] = (w1 << 6u) | (w2 >> 10u);
      idx[14] = (w1 << 11u) | (w2 >> 5u);
      idx[15] = w2;
      prev = w2;
      fv51_acc16<PM>(idx, cb64, xbase, xstride4, xrows, cnt, step * 16u, acc);
    }
  } else if (r == 6u) {
    uint prev = ((const device uint*)(sbuf + 8u * 384u + 256u))[lane];
    for (uint step = 0; step < 9u; step++) {
      const device uint8_t* sb = sbuf + step * 384u;
      uint2 v = ((const device uint2*)sb)[lane];
      uint w0 = v.x, w1 = v.y;
      uint w2 = ((const device uint*)(sb + 256u))[lane];
      idx[0]  = fv51_fshl(prev, w0, 6u);
      idx[1]  = fv51_fshl(prev, w0, 12u);
      idx[2]  = w0 >> 14u;
      idx[3]  = w0 >> 8u;
      idx[4]  = w0 >> 2u;
      idx[5]  = fv51_fshl(w0, w1, 4u);
      idx[6]  = fv51_fshl(w0, w1, 10u);
      idx[7]  = w1 >> 16u;
      idx[8]  = w1 >> 10u;
      idx[9]  = w1 >> 4u;
      idx[10] = fv51_fshl(w1, w2, 2u);
      idx[11] = fv51_fshl(w1, w2, 8u);
      idx[12] = fv51_fshl(w1, w2, 14u);
      idx[13] = w2 >> 12u;
      idx[14] = w2 >> 6u;
      idx[15] = w2;
      prev = w2;
      fv51_acc16<PM>(idx, cb64, xbase, xstride4, xrows, cnt, step * 16u, acc);
    }
  } else if (r == 7u) {
    uint prev = (uint)((const device uint16_t*)(sbuf + 8u * 448u + 384u))[lane];
    for (uint step = 0; step < 9u; step++) {
      const device uint8_t* sb = sbuf + step * 448u;
      uint2 v = ((const device uint2*)sb)[lane];
      uint w0 = v.x, w1 = v.y;
      uint w2 = ((const device uint*)(sb + 256u))[lane];
      uint w3 = (uint)((const device uint16_t*)(sb + 384u))[lane];
      idx[0]  = fv51_fshl(prev, w0, 7u);
      idx[1]  = fv51_fshl(prev, w0, 14u);
      idx[2]  = w0 >> 11u;
      idx[3]  = w0 >> 4u;
      idx[4]  = fv51_fshl(w0, w1, 3u);
      idx[5]  = fv51_fshl(w0, w1, 10u);
      idx[6]  = w1 >> 15u;
      idx[7]  = w1 >> 8u;
      idx[8]  = w1 >> 1u;
      idx[9]  = fv51_fshl(w1, w2, 6u);
      idx[10] = fv51_fshl(w1, w2, 13u);
      idx[11] = w2 >> 12u;
      idx[12] = w2 >> 5u;
      idx[13] = (w2 << 2u) | (w3 >> 14u);
      idx[14] = (w2 << 9u) | (w3 >> 7u);
      idx[15] = w3;
      prev = w3;
      fv51_acc16<PM>(idx, cb64, xbase, xstride4, xrows, cnt, step * 16u, acc);
    }
  } else {  // r == 8u
    const device uint4* s8 = (const device uint4*)sbuf;
    uint prev = s8[8u * 32u + lane].w;
    for (uint step = 0; step < 9u; step++) {
      uint4 v = s8[step * 32u + lane];
      idx[0]  = fv51_fshl(prev, v.x, 8u);
      idx[1]  = v.x >> 16u;
      idx[2]  = v.x >> 8u;
      idx[3]  = v.x;
      idx[4]  = fv51_fshl(v.x, v.y, 8u);
      idx[5]  = v.y >> 16u;
      idx[6]  = v.y >> 8u;
      idx[7]  = v.y;
      idx[8]  = fv51_fshl(v.y, v.z, 8u);
      idx[9]  = v.z >> 16u;
      idx[10] = v.z >> 8u;
      idx[11] = v.z;
      idx[12] = fv51_fshl(v.z, v.w, 8u);
      idx[13] = v.w >> 16u;
      idx[14] = v.w >> 8u;
      idx[15] = v.w;
      prev = v.w;
      fv51_acc16<PM>(idx, cb64, xbase, xstride4, xrows, cnt, step * 16u, acc);
    }
  }

  for (int c = 0; c < cnt; c++) red[(sg * (uint)PM + (uint)c) * 32u + lane] = acc[c];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int src_row = (int)(tg.x * 32u + lane);
    const float scale = float(al[(size_t)e * (size_t)a.N + (size_t)src_row]);
    const int dst_row = a.is_dn ? src_row : (src_row < a.I ? (2 * src_row) : (2 * (src_row - a.I) + 1));
    for (int c = 0; c < cnt; c++) {
      float sum = red[(uint)c * 32u + lane];
      for (uint s = 1; s < (uint)NSTREAMS; s++) sum += red[(s * (uint)PM + (uint)c) * 32u + lane];
      y[(size_t)pairs[c] * (size_t)a.N + (size_t)dst_row] = bfloat(sum * scale);
    }
  }
}

#define FV51_MOE_KERNEL(NAME, NSTREAMS, PM) \
kernel void NAME(const device uint8_t* pay [[buffer(0)]], const device half* al [[buffer(1)]], \
                 const device uint4* meta [[buffer(2)]], const device half4* cb64 [[buffer(3)]], \
                 const device half* x_rot [[buffer(4)]], const device int* grp [[buffer(5)]], \
                 device bfloat* y [[buffer(6)]], constant Fv51MoeArgs& a [[buffer(7)]], \
                 uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[NSTREAMS * PM * 32]; \
  fv51_moe_impl<NSTREAMS, PM>(pay, al, meta, cb64, x_rot, grp, y, a, tg, sg, lane, red); \
}

FV51_MOE_KERNEL(fv51_moe_gu_p1, 4, 1)
FV51_MOE_KERNEL(fv51_moe_gu_p2, 4, 2)
FV51_MOE_KERNEL(fv51_moe_gu_p4, 4, 4)
FV51_MOE_KERNEL(fv51_moe_gu_p8, 4, 8)
FV51_MOE_KERNEL(fv51_moe_dn_p1, 2, 1)
FV51_MOE_KERNEL(fv51_moe_dn_p2, 2, 2)
FV51_MOE_KERNEL(fv51_moe_dn_p4, 2, 4)
FV51_MOE_KERNEL(fv51_moe_dn_p8, 2, 8)

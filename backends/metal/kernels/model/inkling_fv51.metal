// Native FV51MAC1 sub-2-bit trellis MoE kernels for Inkling 2 Mini / Neutrino-2 (Apache-2.0).
// - Uses 128 KB exp_cb128k (pre-scaled by 8/9) for 4x smaller cache footprint vs 512 KB cb64.
// - fv51_rot2304 / fv51_rot1152: warp-accelerated FWHT (simd_shuffle_xor) + Q * sg rotation.
// - fv51_moe_{gu,dn}_p1: dedicated half4 FMA single-token decode kernel (zero register spills).
// - fv51_moe_{gu,dn}_p{2,4,8}: grouped GEMV for small batches (2 <= T <= 8).
// - fv51_mm_tiles + fv51_moe_mm_{gu,dn}: BM=64 x BN=32 tiled simdgroup_matrix (8x8x8 MMA)
//   with all 4 simdgroups decoding sh_W in parallel for prefill & large batches (T > 8).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using DT2 = dextents<int32_t, 2>;

static inline uint fv51_fshl(uint a, uint b, uint s) {
  return (a << s) | (b >> (32u - s));
}

// Fast 128 KB codebook lookup (bit-identical to 512 KB cb64, 4x smaller cache footprint).
static inline half4 fv51_cb128(uint s, const device half4* cb128k) {
  uint s16 = s & 0xFFFFu;
  uint h = ((s16 ^ (s16 >> 8u)) * 0x88b5u) & 0xFFFFu;
  h = ((h ^ (h >> 7u)) * 0xdb2du) & 0xFFFFu;
  uint idx14 = ((h ^ (h >> 9u)) & 0x3FFu) | (h & 0x0C00u) | ((h >> 2u) & 0x3000u);
  half4 w = cb128k[idx14];
  w.z = (h & 0x1000u) ? -w.z : w.z;
  w.w = (h & 0x2000u) ? -w.w : w.w;
  return w;
}

// Forward input rotation: x_rot = (Q (x) H_M) (sg * x), K = 9 * M (M = 256 or 128).
// Batches all 9 blocks across each inter-warp step -> ONLY 3 barriers total for M=256 (vs 27), 2 barriers for M=128 (vs 18)!
template <int M>
static inline void fv51_rot_impl(const device bfloat* x, const device float* Q, const device float* sg,
                                 device half* out, uint row, uint tid, threadgroup float* smem) {
  float vals[9];
  const float inv_sqrt_m = (M == 256) ? 0.0625f : 0.0883883476f;
  const device bfloat* xr = x + (size_t)row * (9 * M);
  const uint lane = tid & 31u;
  for (int b = 0; b < 9; b++) {
    uint idx = (uint)(b * M) + tid;
    float v = float(xr[idx]) * sg[idx];
    for (uint step = 1u; step < 32u; step <<= 1) {
      float p = simd_shuffle_xor(v, (ushort)step);
      v = ((lane & step) == 0u) ? (v + p) : (p - v);
    }
    vals[b] = v;
    smem[b * M + tid] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint cur_off = 0u;
  for (uint step = 32u; step < (uint)M; step <<= 1) {
    uint partner = tid ^ step;
    uint nxt_off = cur_off ^ (uint)(9 * M);
    bool more = ((step << 1) < (uint)M);
    for (int b = 0; b < 9; b++) {
      float p = smem[cur_off + (uint)(b * M) + partner];
      float v = (tid < partner) ? (vals[b] + p) : (p - vals[b]);
      vals[b] = v;
      if (more) smem[nxt_off + (uint)(b * M) + tid] = v;
    }
    if (more) {
      cur_off = nxt_off;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (int b = 0; b < 9; b++) vals[b] *= inv_sqrt_m;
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
  threadgroup float smem[2 * 9 * 256];
  fv51_rot_impl<256>(x, Q, sg, out, tg, tid, smem);
}

kernel void fv51_rot1152(const device bfloat* x [[buffer(0)]], const device float* Q [[buffer(1)]],
                         const device float* sg [[buffer(2)]], device half* out [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float smem[2 * 9 * 128];
  fv51_rot_impl<128>(x, Q, sg, out, tg, tid, smem);
}

struct Fv51MoeArgs {
  int N;       // 2304
  int I;       // 1152 (used when is_dn == 0)
  int xdiv;    // 8 for gu (pair / 8 = token row), 1 for dn
  int direct;  // 1 when T == 1 (grp buffer holds raw idx[8])
  int is_dn;   // 0 for gu (4 streams, K=2304, interleaved output), 1 for dn (2 streams, K=1152)
};

// Fast single-token half4 FMA accumulation (PM == 1: 1 half4 register, zero spills, 2x ALU throughput).
static inline void fv51_do4_p1(uint i0, uint i1, uint i2, uint i3,
                               const device half4* cb128k, const device half4* xr,
                               thread half4& acc) {
  acc = fma(fv51_cb128(i0, cb128k), xr[0], acc);
  acc = fma(fv51_cb128(i1, cb128k), xr[1], acc);
  acc = fma(fv51_cb128(i2, cb128k), xr[2], acc);
  acc = fma(fv51_cb128(i3, cb128k), xr[3], acc);
}

// Compile-time CNT half4 FMA accumulation (zero stack spills, 2x ALU throughput).
template <int CNT>
static inline void fv51_do4_c(uint i0, uint i1, uint i2, uint i3,
                              const device half4* cb128k, const device half4* xbase, uint xstride4,
                              const thread int* xrows, uint col0, thread half4* acc) {
  half4 w0 = fv51_cb128(i0, cb128k);
  half4 w1 = fv51_cb128(i1, cb128k);
  half4 w2 = fv51_cb128(i2, cb128k);
  half4 w3 = fv51_cb128(i3, cb128k);
#pragma unroll
  for (int c = 0; c < CNT; c++) {
    const device half4* xr = xbase + (size_t)xrows[c] * xstride4 + col0;
    acc[c] = fma(w0, xr[0], acc[c]);
    acc[c] = fma(w1, xr[1], acc[c]);
    acc[c] = fma(w2, xr[2], acc[c]);
    acc[c] = fma(w3, xr[3], acc[c]);
  }
}

template <int NSTREAMS, int CNT>
static inline void fv51_moe_scan_c(const device uint8_t* sbuf, uint r, const device half4* cb128k,
                                   const device half4* xbase, uint xstride4, const thread int* xrows,
                                   uint lane, thread float* out_acc) {
  half4 acc[CNT];
#pragma unroll
  for (int c = 0; c < CNT; c++) acc[c] = half4(0.h);

  if (r == 4u) {
    const device uint2* s4 = (const device uint2*)sbuf;
    uint prev = s4[8u * 32u + lane].y;
    for (uint step = 0; step < 9u; step++) {
      uint2 v = s4[step * 32u + lane];
      uint w0 = v.x, w1 = v.y, col0 = step * 16u;
      fv51_do4_c<CNT>(fv51_fshl(prev, w0, 4u), fv51_fshl(prev, w0, 8u), fv51_fshl(prev, w0, 12u), w0 >> 16u, cb128k, xbase, xstride4, xrows, col0 + 0u, acc);
      fv51_do4_c<CNT>(w0 >> 12u, w0 >> 8u, w0 >> 4u, w0, cb128k, xbase, xstride4, xrows, col0 + 4u, acc);
      fv51_do4_c<CNT>(fv51_fshl(w0, w1, 4u), fv51_fshl(w0, w1, 8u), fv51_fshl(w0, w1, 12u), w1 >> 16u, cb128k, xbase, xstride4, xrows, col0 + 8u, acc);
      fv51_do4_c<CNT>(w1 >> 12u, w1 >> 8u, w1 >> 4u, w1, cb128k, xbase, xstride4, xrows, col0 + 12u, acc);
      prev = w1;
    }
  } else if (r == 5u) {
    uint prev = (uint)((const device uint16_t*)(sbuf + 8u * 320u + 256u))[lane];
    for (uint step = 0; step < 9u; step++) {
      const device uint8_t* sb = sbuf + step * 320u;
      uint2 v = ((const device uint2*)sb)[lane];
      uint w0 = v.x, w1 = v.y, w2 = (uint)((const device uint16_t*)(sb + 256u))[lane], col0 = step * 16u;
      fv51_do4_c<CNT>(fv51_fshl(prev, w0, 5u), fv51_fshl(prev, w0, 10u), fv51_fshl(prev, w0, 15u), w0 >> 12u, cb128k, xbase, xstride4, xrows, col0 + 0u, acc);
      fv51_do4_c<CNT>(w0 >> 7u, w0 >> 2u, fv51_fshl(w0, w1, 3u), fv51_fshl(w0, w1, 8u), cb128k, xbase, xstride4, xrows, col0 + 4u, acc);
      fv51_do4_c<CNT>(fv51_fshl(w0, w1, 13u), w1 >> 14u, w1 >> 9u, w1 >> 4u, cb128k, xbase, xstride4, xrows, col0 + 8u, acc);
      fv51_do4_c<CNT>((w1 << 1u) | (w2 >> 15u), (w1 << 6u) | (w2 >> 10u), (w1 << 11u) | (w2 >> 5u), w2, cb128k, xbase, xstride4, xrows, col0 + 12u, acc);
      prev = w2;
    }
  } else if (r == 6u) {
    uint prev = ((const device uint*)(sbuf + 8u * 384u + 256u))[lane];
    for (uint step = 0; step < 9u; step++) {
      const device uint8_t* sb = sbuf + step * 384u;
      uint2 v = ((const device uint2*)sb)[lane];
      uint w0 = v.x, w1 = v.y, w2 = ((const device uint*)(sb + 256u))[lane], col0 = step * 16u;
      fv51_do4_c<CNT>(fv51_fshl(prev, w0, 6u), fv51_fshl(prev, w0, 12u), w0 >> 14u, w0 >> 8u, cb128k, xbase, xstride4, xrows, col0 + 0u, acc);
      fv51_do4_c<CNT>(w0 >> 2u, fv51_fshl(w0, w1, 4u), fv51_fshl(w0, w1, 10u), w1 >> 16u, cb128k, xbase, xstride4, xrows, col0 + 4u, acc);
      fv51_do4_c<CNT>(w1 >> 10u, w1 >> 4u, fv51_fshl(w1, w2, 2u), fv51_fshl(w1, w2, 8u), cb128k, xbase, xstride4, xrows, col0 + 8u, acc);
      fv51_do4_c<CNT>(fv51_fshl(w1, w2, 14u), w2 >> 12u, w2 >> 6u, w2, cb128k, xbase, xstride4, xrows, col0 + 12u, acc);
      prev = w2;
    }
  } else if (r == 7u) {
    uint prev = (uint)((const device uint16_t*)(sbuf + 8u * 448u + 384u))[lane];
    for (uint step = 0; step < 9u; step++) {
      const device uint8_t* sb = sbuf + step * 448u;
      uint2 v = ((const device uint2*)sb)[lane];
      uint w0 = v.x, w1 = v.y, w2 = ((const device uint*)(sb + 256u))[lane], w3 = (uint)((const device uint16_t*)(sb + 384u))[lane], col0 = step * 16u;
      fv51_do4_c<CNT>(fv51_fshl(prev, w0, 7u), fv51_fshl(prev, w0, 14u), w0 >> 11u, w0 >> 4u, cb128k, xbase, xstride4, xrows, col0 + 0u, acc);
      fv51_do4_c<CNT>(fv51_fshl(w0, w1, 3u), fv51_fshl(w0, w1, 10u), w1 >> 15u, w1 >> 8u, cb128k, xbase, xstride4, xrows, col0 + 4u, acc);
      fv51_do4_c<CNT>(w1 >> 1u, fv51_fshl(w1, w2, 6u), fv51_fshl(w1, w2, 13u), w2 >> 12u, cb128k, xbase, xstride4, xrows, col0 + 8u, acc);
      fv51_do4_c<CNT>(w2 >> 5u, (w2 << 2u) | (w3 >> 14u), (w2 << 9u) | (w3 >> 7u), w3, cb128k, xbase, xstride4, xrows, col0 + 12u, acc);
      prev = w3;
    }
  } else {  // r == 8u
    const device uint4* s8 = (const device uint4*)sbuf;
    uint prev = s8[8u * 32u + lane].w;
    for (uint step = 0; step < 9u; step++) {
      uint4 v = s8[step * 32u + lane];
      uint col0 = step * 16u;
      fv51_do4_c<CNT>(fv51_fshl(prev, v.x, 8u), v.x >> 16u, v.x >> 8u, v.x, cb128k, xbase, xstride4, xrows, col0 + 0u, acc);
      fv51_do4_c<CNT>(fv51_fshl(v.x, v.y, 8u), v.y >> 16u, v.y >> 8u, v.y, cb128k, xbase, xstride4, xrows, col0 + 4u, acc);
      fv51_do4_c<CNT>(fv51_fshl(v.y, v.z, 8u), v.z >> 16u, v.z >> 8u, v.z, cb128k, xbase, xstride4, xrows, col0 + 8u, acc);
      fv51_do4_c<CNT>(fv51_fshl(v.z, v.w, 8u), v.w >> 16u, v.w >> 8u, v.w, cb128k, xbase, xstride4, xrows, col0 + 12u, acc);
      prev = v.w;
    }
  }
#pragma unroll
  for (int c = 0; c < CNT; c++) {
    float4 fv = float4(acc[c]);
    out_acc[c] = (fv.x + fv.y) + (fv.z + fv.w);
  }
}

// Dedicated single-token (T == 1) native FV51MAC1 MoE GEMV with half4 FMA and 128 KB codebook.
template <int NSTREAMS>
static inline void fv51_moe_p1_impl(const device uint8_t* pay, const device half* al,
                                    const device uint4* meta, const device half4* cb128k,
                                    const device half* x_rot, const device int* idx_buf,
                                    device bfloat* y, constant Fv51MoeArgs& a,
                                    uint3 tg, uint sg, uint lane,
                                    threadgroup float* red) {
  const int p = (int)tg.y;
  const int e = idx_buf[p];
  const int xrow = p / a.xdiv;

  const uint4 em = meta[e];
  const uint r = a.is_dn ? em.y : em.x;
  const uint eoff = a.is_dn ? em.w : em.z;
  const uint stream_bytes = 9u * 64u * r;
  const device uint8_t* sbuf = pay + (size_t)eoff + ((size_t)tg.x * (uint)NSTREAMS + sg) * (size_t)stream_bytes;
  const device half4* xbase = (const device half4*)x_rot + (size_t)xrow * (uint)(NSTREAMS * 144) + (size_t)sg * 144u;

  half4 acc = half4(0.h);

  if (r == 4u) {
    const device uint2* s4 = (const device uint2*)sbuf;
    uint prev = s4[8u * 32u + lane].y;
    for (uint step = 0; step < 9u; step++) {
      uint2 v = s4[step * 32u + lane];
      uint w0 = v.x, w1 = v.y;
      const device half4* xr = xbase + step * 16u;
      fv51_do4_p1(fv51_fshl(prev, w0, 4u), fv51_fshl(prev, w0, 8u), fv51_fshl(prev, w0, 12u), w0 >> 16u, cb128k, xr + 0u, acc);
      fv51_do4_p1(w0 >> 12u, w0 >> 8u, w0 >> 4u, w0, cb128k, xr + 4u, acc);
      fv51_do4_p1(fv51_fshl(w0, w1, 4u), fv51_fshl(w0, w1, 8u), fv51_fshl(w0, w1, 12u), w1 >> 16u, cb128k, xr + 8u, acc);
      fv51_do4_p1(w1 >> 12u, w1 >> 8u, w1 >> 4u, w1, cb128k, xr + 12u, acc);
      prev = w1;
    }
  } else if (r == 5u) {
    uint prev = (uint)((const device uint16_t*)(sbuf + 8u * 320u + 256u))[lane];
    for (uint step = 0; step < 9u; step++) {
      const device uint8_t* sb = sbuf + step * 320u;
      uint2 v = ((const device uint2*)sb)[lane];
      uint w0 = v.x, w1 = v.y, w2 = (uint)((const device uint16_t*)(sb + 256u))[lane];
      const device half4* xr = xbase + step * 16u;
      fv51_do4_p1(fv51_fshl(prev, w0, 5u), fv51_fshl(prev, w0, 10u), fv51_fshl(prev, w0, 15u), w0 >> 12u, cb128k, xr + 0u, acc);
      fv51_do4_p1(w0 >> 7u, w0 >> 2u, fv51_fshl(w0, w1, 3u), fv51_fshl(w0, w1, 8u), cb128k, xr + 4u, acc);
      fv51_do4_p1(fv51_fshl(w0, w1, 13u), w1 >> 14u, w1 >> 9u, w1 >> 4u, cb128k, xr + 8u, acc);
      fv51_do4_p1((w1 << 1u) | (w2 >> 15u), (w1 << 6u) | (w2 >> 10u), (w1 << 11u) | (w2 >> 5u), w2, cb128k, xr + 12u, acc);
      prev = w2;
    }
  } else if (r == 6u) {
    uint prev = ((const device uint*)(sbuf + 8u * 384u + 256u))[lane];
    for (uint step = 0; step < 9u; step++) {
      const device uint8_t* sb = sbuf + step * 384u;
      uint2 v = ((const device uint2*)sb)[lane];
      uint w0 = v.x, w1 = v.y, w2 = ((const device uint*)(sb + 256u))[lane];
      const device half4* xr = xbase + step * 16u;
      fv51_do4_p1(fv51_fshl(prev, w0, 6u), fv51_fshl(prev, w0, 12u), w0 >> 14u, w0 >> 8u, cb128k, xr + 0u, acc);
      fv51_do4_p1(w0 >> 2u, fv51_fshl(w0, w1, 4u), fv51_fshl(w0, w1, 10u), w1 >> 16u, cb128k, xr + 4u, acc);
      fv51_do4_p1(w1 >> 10u, w1 >> 4u, fv51_fshl(w1, w2, 2u), fv51_fshl(w1, w2, 8u), cb128k, xr + 8u, acc);
      fv51_do4_p1(fv51_fshl(w1, w2, 14u), w2 >> 12u, w2 >> 6u, w2, cb128k, xr + 12u, acc);
      prev = w2;
    }
  } else if (r == 7u) {
    uint prev = (uint)((const device uint16_t*)(sbuf + 8u * 448u + 384u))[lane];
    for (uint step = 0; step < 9u; step++) {
      const device uint8_t* sb = sbuf + step * 448u;
      uint2 v = ((const device uint2*)sb)[lane];
      uint w0 = v.x, w1 = v.y, w2 = ((const device uint*)(sb + 256u))[lane], w3 = (uint)((const device uint16_t*)(sb + 384u))[lane];
      const device half4* xr = xbase + step * 16u;
      fv51_do4_p1(fv51_fshl(prev, w0, 7u), fv51_fshl(prev, w0, 14u), w0 >> 11u, w0 >> 4u, cb128k, xr + 0u, acc);
      fv51_do4_p1(fv51_fshl(w0, w1, 3u), fv51_fshl(w0, w1, 10u), w1 >> 15u, w1 >> 8u, cb128k, xr + 4u, acc);
      fv51_do4_p1(w1 >> 1u, fv51_fshl(w1, w2, 6u), fv51_fshl(w1, w2, 13u), w2 >> 12u, cb128k, xr + 8u, acc);
      fv51_do4_p1(w2 >> 5u, (w2 << 2u) | (w3 >> 14u), (w2 << 9u) | (w3 >> 7u), w3, cb128k, xr + 12u, acc);
      prev = w3;
    }
  } else {  // r == 8u
    const device uint4* s8 = (const device uint4*)sbuf;
    uint prev = s8[8u * 32u + lane].w;
    for (uint step = 0; step < 9u; step++) {
      uint4 v = s8[step * 32u + lane];
      const device half4* xr = xbase + step * 16u;
      fv51_do4_p1(fv51_fshl(prev, v.x, 8u), v.x >> 16u, v.x >> 8u, v.x, cb128k, xr + 0u, acc);
      fv51_do4_p1(fv51_fshl(v.x, v.y, 8u), v.y >> 16u, v.y >> 8u, v.y, cb128k, xr + 4u, acc);
      fv51_do4_p1(fv51_fshl(v.y, v.z, 8u), v.z >> 16u, v.z >> 8u, v.z, cb128k, xr + 8u, acc);
      fv51_do4_p1(fv51_fshl(v.z, v.w, 8u), v.w >> 16u, v.w >> 8u, v.w, cb128k, xr + 12u, acc);
      prev = v.w;
    }
  }

  float4 fv = float4(acc);
  red[sg * 32u + lane] = (fv.x + fv.y) + (fv.z + fv.w);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int src_row = (int)(tg.x * 32u + lane);
    const float scale = float(al[(size_t)e * (size_t)a.N + (size_t)src_row]);
    const int dst_row = a.is_dn ? src_row : (src_row < a.I ? (2 * src_row) : (2 * (src_row - a.I) + 1));
    float sum = red[lane];
    for (uint s = 1; s < (uint)NSTREAMS; s++) sum += red[s * 32u + lane];
    y[(size_t)p * (size_t)a.N + (size_t)dst_row] = bfloat(sum * scale);
  }
}

// Grouped native FV51MAC1 MoE GEMV for small batches (2 <= T <= 8).
template <int NSTREAMS, int PM>
static inline void fv51_moe_impl(const device uint8_t* pay, const device half* al,
                                 const device uint4* meta, const device half4* cb128k,
                                 const device half* x_rot, const device int* grp,
                                 device bfloat* y, constant Fv51MoeArgs& a,
                                 uint3 tg, uint sg, uint lane,
                                 threadgroup float* red) {
  const int nu = grp[0];
  if ((int)tg.y >= nu) return;
  const int base = 1 + (int)tg.y * 10;
  const int e = grp[base];
  const int cnt = grp[base + 1];
  int pairs[PM];
  int xrows[PM];
  for (int c = 0; c < cnt; c++) {
    int p = grp[base + 2 + c];
    pairs[c] = p;
    xrows[c] = p / a.xdiv;
  }

  const uint4 em = meta[e];
  const uint r = a.is_dn ? em.y : em.x;
  const uint eoff = a.is_dn ? em.w : em.z;
  const uint stream_bytes = 9u * 64u * r;
  const device uint8_t* sbuf = pay + (size_t)eoff + ((size_t)tg.x * (uint)NSTREAMS + sg) * (size_t)stream_bytes;
  const device half4* xbase = (const device half4*)x_rot + (size_t)sg * 144u;
  const uint xstride4 = (uint)(NSTREAMS * 144);

  float acc[PM];
  if (cnt == 1) {
    fv51_moe_scan_c<NSTREAMS, 1>(sbuf, r, cb128k, xbase, xstride4, xrows, lane, acc);
  } else if (cnt == 2) {
    fv51_moe_scan_c<NSTREAMS, 2>(sbuf, r, cb128k, xbase, xstride4, xrows, lane, acc);
  } else if (PM >= 4 && cnt == 3) {
    fv51_moe_scan_c<NSTREAMS, 3>(sbuf, r, cb128k, xbase, xstride4, xrows, lane, acc);
  } else if (PM >= 4 && cnt == 4) {
    fv51_moe_scan_c<NSTREAMS, 4>(sbuf, r, cb128k, xbase, xstride4, xrows, lane, acc);
  } else {
    // cnt in 5..8: single-pass 8-wide half4 FMA (reads & decodes weights ONCE instead of twice!)
    int xr8[8];
#pragma unroll
    for (int c = 0; c < 8; c++) xr8[c] = xrows[min(c, cnt - 1)];
    float a8[8];
    fv51_moe_scan_c<NSTREAMS, 8>(sbuf, r, cb128k, xbase, xstride4, xr8, lane, a8);
    for (int c = 0; c < cnt; c++) acc[c] = a8[c];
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

kernel void fv51_moe_gu_p1(const device uint8_t* pay [[buffer(0)]], const device half* al [[buffer(1)]],
                           const device uint4* meta [[buffer(2)]], const device half4* cb128k [[buffer(3)]],
                           const device half* x_rot [[buffer(4)]], const device int* grp [[buffer(5)]],
                           device bfloat* y [[buffer(6)]], constant Fv51MoeArgs& a [[buffer(7)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[4 * 32];
  fv51_moe_p1_impl<4>(pay, al, meta, cb128k, x_rot, grp, y, a, tg, sg, lane, red);
}

kernel void fv51_moe_dn_p1(const device uint8_t* pay [[buffer(0)]], const device half* al [[buffer(1)]],
                           const device uint4* meta [[buffer(2)]], const device half4* cb128k [[buffer(3)]],
                           const device half* x_rot [[buffer(4)]], const device int* grp [[buffer(5)]],
                           device bfloat* y [[buffer(6)]], constant Fv51MoeArgs& a [[buffer(7)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[2 * 32];
  fv51_moe_p1_impl<2>(pay, al, meta, cb128k, x_rot, grp, y, a, tg, sg, lane, red);
}

#define FV51_MOE_KERNEL(NAME, NSTREAMS, PM) \
kernel void NAME(const device uint8_t* pay [[buffer(0)]], const device half* al [[buffer(1)]], \
                 const device uint4* meta [[buffer(2)]], const device half4* cb128k [[buffer(3)]], \
                 const device half* x_rot [[buffer(4)]], const device int* grp [[buffer(5)]], \
                 device bfloat* y [[buffer(6)]], constant Fv51MoeArgs& a [[buffer(7)]], \
                 uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
  threadgroup float red[NSTREAMS * PM * 32]; \
  fv51_moe_impl<NSTREAMS, PM>(pay, al, meta, cb128k, x_rot, grp, y, a, tg, sg, lane, red); \
}

FV51_MOE_KERNEL(fv51_moe_gu_p2, 4, 2)
FV51_MOE_KERNEL(fv51_moe_gu_p4, 4, 4)
FV51_MOE_KERNEL(fv51_moe_gu_p8, 4, 8)
FV51_MOE_KERNEL(fv51_moe_dn_p2, 2, 2)
FV51_MOE_KERNEL(fv51_moe_dn_p4, 2, 4)
FV51_MOE_KERNEL(fv51_moe_dn_p8, 2, 8)

// ---- Tiled simdgroup_matrix (8x8x8 MMA) MoE GEMM for prefill & large batches (T > 8) ----
struct Fv51Tile { int e, s0, cnt, pad; };

kernel void fv51_mm_tiles(const device int* offs [[buffer(0)]], device Fv51Tile* tiles [[buffer(1)]],
                          device int* ntiles [[buffer(2)]], constant int& E [[buffer(3)]],
                          uint tid [[thread_position_in_grid]]) {
  if (tid != 0u) return;
  int nt = 0;
  for (int e = 0; e < E; e++) {
    int a = offs[e], b = offs[e + 1];
    for (int s = a; s < b; s += 128) {
      int c = min(128, b - s);
      tiles[nt++] = Fv51Tile{e, s, c, 0};
    }
  }
  ntiles[0] = nt;
}

// Parallel 8-simdgroup weight decode: b = sg >> 2 (block 0 or 1), q = sg & 3 (quarter 0..3).
// Carries `prev` in register for q == 0 (zero extra global loads per step!).
static inline void fv51_decode_row64_q(const device uint8_t* sbuf, uint r, uint step, uint q, uint lane,
                                       thread uint& prev, const device half4* cb128k, threadgroup half4* dst4) {
  uint i0 = 0, i1 = 0, i2 = 0, i3 = 0;
  if (r == 4u) {
    uint2 v = ((const device uint2*)sbuf)[step * 32u + lane];
    uint w0 = v.x, w1 = v.y;
    if (q == 0u)      { i0 = fv51_fshl(prev, w0, 4u); i1 = fv51_fshl(prev, w0, 8u); i2 = fv51_fshl(prev, w0, 12u); i3 = w0 >> 16u; prev = w1; }
    else if (q == 1u) { i0 = w0 >> 12u;               i1 = w0 >> 8u;                i2 = w0 >> 4u;                 i3 = w0; }
    else if (q == 2u) { i0 = fv51_fshl(w0, w1, 4u);   i1 = fv51_fshl(w0, w1, 8u);   i2 = fv51_fshl(w0, w1, 12u);   i3 = w1 >> 16u; }
    else              { i0 = w1 >> 12u;               i1 = w1 >> 8u;                i2 = w1 >> 4u;                 i3 = w1; }
  } else if (r == 5u) {
    const device uint8_t* sb = sbuf + step * 320u;
    uint2 v = ((const device uint2*)sb)[lane];
    uint w0 = v.x, w1 = v.y, w2 = (uint)((const device uint16_t*)(sb + 256u))[lane];
    if (q == 0u)      { i0 = fv51_fshl(prev, w0, 5u); i1 = fv51_fshl(prev, w0, 10u); i2 = fv51_fshl(prev, w0, 15u); i3 = w0 >> 12u; prev = w2; }
    else if (q == 1u) { i0 = w0 >> 7u;                i1 = w0 >> 2u;                 i2 = fv51_fshl(w0, w1, 3u);    i3 = fv51_fshl(w0, w1, 8u); }
    else if (q == 2u) { i0 = fv51_fshl(w0, w1, 13u);  i1 = w1 >> 14u;                i2 = w1 >> 9u;                 i3 = w1 >> 4u; }
    else              { i0 = (w1 << 1u) | (w2 >> 15u); i1 = (w1 << 6u) | (w2 >> 10u); i2 = (w1 << 11u) | (w2 >> 5u); i3 = w2; }
  } else if (r == 6u) {
    const device uint8_t* sb = sbuf + step * 384u;
    uint2 v = ((const device uint2*)sb)[lane];
    uint w0 = v.x, w1 = v.y, w2 = ((const device uint*)(sb + 256u))[lane];
    if (q == 0u)      { i0 = fv51_fshl(prev, w0, 6u); i1 = fv51_fshl(prev, w0, 12u); i2 = w0 >> 14u;                i3 = w0 >> 8u; prev = w2; }
    else if (q == 1u) { i0 = w0 >> 2u;                i1 = fv51_fshl(w0, w1, 4u);    i2 = fv51_fshl(w0, w1, 10u);   i3 = w1 >> 16u; }
    else if (q == 2u) { i0 = w1 >> 10u;               i1 = w1 >> 4u;                 i2 = fv51_fshl(w1, w2, 2u);    i3 = fv51_fshl(w1, w2, 8u); }
    else              { i0 = fv51_fshl(w1, w2, 14u);  i1 = w2 >> 12u;                i2 = w2 >> 6u;                 i3 = w2; }
  } else if (r == 7u) {
    const device uint8_t* sb = sbuf + step * 448u;
    uint2 v = ((const device uint2*)sb)[lane];
    uint w0 = v.x, w1 = v.y, w2 = ((const device uint*)(sb + 256u))[lane], w3 = (uint)((const device uint16_t*)(sb + 384u))[lane];
    if (q == 0u)      { i0 = fv51_fshl(prev, w0, 7u); i1 = fv51_fshl(prev, w0, 14u); i2 = w0 >> 11u;                i3 = w0 >> 4u; prev = w3; }
    else if (q == 1u) { i0 = fv51_fshl(w0, w1, 3u);   i1 = fv51_fshl(w0, w1, 10u);   i2 = w1 >> 15u;                i3 = w1 >> 8u; }
    else if (q == 2u) { i0 = w1 >> 1u;                i1 = fv51_fshl(w1, w2, 6u);    i2 = fv51_fshl(w1, w2, 13u);   i3 = w2 >> 12u; }
    else              { i0 = w2 >> 5u;                i1 = (w2 << 2u) | (w3 >> 14u); i2 = (w2 << 9u) | (w3 >> 7u);  i3 = w3; }
  } else {  // r == 8u
    uint4 v = ((const device uint4*)sbuf)[step * 32u + lane];
    if (q == 0u)      { i0 = fv51_fshl(prev, v.x, 8u); i1 = v.x >> 16u; i2 = v.x >> 8u; i3 = v.x; prev = v.w; }
    else if (q == 1u) { i0 = fv51_fshl(v.x, v.y, 8u);  i1 = v.y >> 16u; i2 = v.y >> 8u; i3 = v.y; }
    else if (q == 2u) { i0 = fv51_fshl(v.y, v.z, 8u);  i1 = v.z >> 16u; i2 = v.z >> 8u; i3 = v.z; }
    else              { i0 = fv51_fshl(v.z, v.w, 8u);  i1 = v.w >> 16u; i2 = v.w >> 8u; i3 = v.w; }
  }
  dst4[q * 4u + 0u] = fv51_cb128(i0, cb128k);
  dst4[q * 4u + 1u] = fv51_cb128(i1, cb128k);
  dst4[q * 4u + 2u] = fv51_cb128(i2, cb128k);
  dst4[q * 4u + 3u] = fv51_cb128(i3, cb128k);
}

static inline uint fv51_prev_init(const device uint8_t* sbuf, uint r, uint lane) {
  if (r == 4u) return ((const device uint2*)sbuf)[8u * 32u + lane].y;
  if (r == 5u) return (uint)((const device uint16_t*)(sbuf + 8u * 320u + 256u))[lane];
  if (r == 6u) return ((const device uint*)(sbuf + 8u * 384u + 256u))[lane];
  if (r == 7u) return (uint)((const device uint16_t*)(sbuf + 8u * 448u + 384u))[lane];
  return ((const device uint4*)sbuf)[8u * 32u + lane].w;
}

template <int NSTREAMS>
static inline void fv51_moe_mm_impl(const device uint8_t* pay, const device half* al,
                                    const device uint4* meta, const device half4* cb128k,
                                    const device half* x_rot, const device int* perm,
                                    const device Fv51Tile* tiles, const device int* ntiles,
                                    device bfloat* y, constant Fv51MoeArgs& a,
                                    uint3 tg, uint sg, uint lane,
                                    threadgroup half* sh_W, threadgroup half* sh_X,
                                    threadgroup int* sh_xrow) {
  if ((int)tg.y >= ntiles[0]) return;
  const Fv51Tile ti = tiles[tg.y];
  const int e = ti.e, s0 = ti.s0, cnt = ti.cnt;
  const bool has_hi = cnt > 64;

  const uint4 em = meta[e];
  const uint r = a.is_dn ? em.y : em.x;
  const uint eoff = a.is_dn ? em.w : em.z;
  const uint stream_bytes = 9u * 64u * r;
  const device uint8_t* blk_pay0 = pay + (size_t)eoff + (size_t)(tg.x * 2u) * (uint)NSTREAMS * (size_t)stream_bytes;
  const device uint8_t* blk_pay1 = blk_pay0 + (uint)NSTREAMS * (size_t)stream_bytes;

  const uint lid = sg * 32u + lane;
  if (lid < 128u) sh_xrow[lid] = ((int)lid < cnt) ? (a.is_dn ? (s0 + (int)lid) : (perm[s0 + (int)lid] / a.xdiv)) : 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 16 KB TG memory (sh_W 8 KB + sh_X 8 KB) -> 2 TG/core occupancy!
  // Decodes sh_W ONCE for BM=128 tokens (two 64-row NAX matmul2d(64,64,64) passes).
  auto tA = tensor<threadgroup half, DT2, tensor_inline>(sh_X, DT2(64, 64));
  auto tW = tensor<threadgroup half, DT2, tensor_inline>(sh_W, DT2(64, 64));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
  auto acc1 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
  for (uint16_t i = 0; i < acc0.get_capacity(); ++i) { acc0[i] = 0.f; acc1[i] = 0.f; }

  const uint K = (uint)(NSTREAMS * 576);

  for (uint st = 0u; st < (uint)NSTREAMS; st++) {
    const device uint8_t* sbuf0 = blk_pay0 + (size_t)st * (size_t)stream_bytes;
    const device uint8_t* sbuf1 = blk_pay1 + (size_t)st * (size_t)stream_bytes;
    uint prev0 = (sg == 0u) ? fv51_prev_init(sbuf0, r, lane) : 0u;
    uint prev1 = (sg == 0u) ? fv51_prev_init(sbuf1, r, lane) : 0u;
    for (uint step = 0u; step < 9u; step++) {
      fv51_decode_row64_q(sbuf0, r, step, sg, lane, prev0, cb128k, (threadgroup half4*)(sh_W + lane * 64u));
      fv51_decode_row64_q(sbuf1, r, step, sg, lane, prev1, cb128k, (threadgroup half4*)(sh_W + (32u + lane) * 64u));

      const uint k0 = st * 576u + step * 64u;
      for (uint m = lid; m < 1024u; m += 128u) {
        uint tok = m >> 4u;
        uint col4 = m & 15u;
        half4 xv = ((int)tok < cnt)
                       ? ((const device half4*)(x_rot + (size_t)sh_xrow[tok] * K + k0))[col4]
                       : half4(0.h);
        ((threadgroup half4*)sh_X)[m] = xv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tA, tW, acc0);

      if (has_hi) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = lid; m < 1024u; m += 128u) {
          uint tok = 64u + (m >> 4u);
          uint col4 = m & 15u;
          half4 xv = ((int)tok < cnt)
                         ? ((const device half4*)(x_rot + (size_t)sh_xrow[tok] * K + k0))[col4]
                         : half4(0.h);
          ((threadgroup half4*)sh_X)[m] = xv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tA, tW, acc1);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint base_row = tg.x * 64u;
  for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
    auto ix = acc0.get_multidimensional_index(i);
    int nloc = (int)ix[0], tok = (int)ix[1];
    int src_row = (int)base_row + nloc;
    float scale = float(al[(size_t)e * (size_t)a.N + (size_t)src_row]);
    int dst_row = a.is_dn ? src_row : (src_row < a.I ? (2 * src_row) : (2 * (src_row - a.I) + 1));
    if (tok < cnt) y[(size_t)(s0 + tok) * (size_t)a.N + (size_t)dst_row] = bfloat(acc0[i] * scale);
    if (has_hi && (tok + 64) < cnt) y[(size_t)(s0 + tok + 64) * (size_t)a.N + (size_t)dst_row] = bfloat(acc1[i] * scale);
  }
}

kernel void fv51_moe_mm_gu(const device uint8_t* pay [[buffer(0)]], const device half* al [[buffer(1)]],
                           const device uint4* meta [[buffer(2)]], const device half4* cb128k [[buffer(3)]],
                           const device half* x_rot [[buffer(4)]], const device int* perm [[buffer(5)]],
                           const device Fv51Tile* tiles [[buffer(6)]], const device int* ntiles [[buffer(7)]],
                           device bfloat* y [[buffer(8)]], constant Fv51MoeArgs& a [[buffer(9)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half sh_W[64 * 64];
  threadgroup half sh_X[64 * 64];
  threadgroup int sh_xrow[128];
  fv51_moe_mm_impl<4>(pay, al, meta, cb128k, x_rot, perm, tiles, ntiles, y, a, tg, sg, lane, sh_W, sh_X, sh_xrow);
}

kernel void fv51_moe_mm_dn(const device uint8_t* pay [[buffer(0)]], const device half* al [[buffer(1)]],
                           const device uint4* meta [[buffer(2)]], const device half4* cb128k [[buffer(3)]],
                           const device half* x_rot [[buffer(4)]], const device int* perm [[buffer(5)]],
                           const device Fv51Tile* tiles [[buffer(6)]], const device int* ntiles [[buffer(7)]],
                           device bfloat* y [[buffer(8)]], constant Fv51MoeArgs& a [[buffer(9)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half sh_W[64 * 64];
  threadgroup half sh_X[64 * 64];
  threadgroup int sh_xrow[128];
  fv51_moe_mm_impl<2>(pay, al, meta, cb128k, x_rot, perm, tiles, ntiles, y, a, tg, sg, lane, sh_W, sh_X, sh_xrow);
}

// ---- Lightweight BM=16, BN=64, BK=64 NAX MoE GEMM for mid-size concurrency (B = 16..128) ----
// 10 KB TG memory -> high GPU occupancy; every expert with <=16 tokens decodes weights ONCE!
kernel void fv51_mm16_tiles(const device int* offs [[buffer(0)]], device Fv51Tile* tiles [[buffer(1)]],
                            device int* ntiles [[buffer(2)]], constant int& E [[buffer(3)]],
                            uint tid [[thread_position_in_grid]]) {
  if (tid != 0u) return;
  int nt = 0;
  for (int e = 0; e < E; e++) {
    int a = offs[e], b = offs[e + 1];
    for (int s = a; s < b; s += 16) {
      int c = min(16, b - s);
      tiles[nt++] = Fv51Tile{e, s, c, 0};
    }
  }
  ntiles[0] = nt;
}

template <int NSTREAMS>
static inline void fv51_moe_mm16_impl(const device uint8_t* pay, const device half* al,
                                      const device uint4* meta, const device half4* cb128k,
                                      const device half* x_rot, const device int* perm,
                                      const device Fv51Tile* tiles, const device int* ntiles,
                                      device bfloat* y, constant Fv51MoeArgs& a,
                                      uint3 tg, uint sg, uint lane,
                                      threadgroup half* sh_W, threadgroup half* sh_X,
                                      threadgroup int* sh_xrow) {
  if ((int)tg.y >= ntiles[0]) return;
  const Fv51Tile ti = tiles[tg.y];
  const int e = ti.e, s0 = ti.s0, cnt = ti.cnt;

  const uint4 em = meta[e];
  const uint r = a.is_dn ? em.y : em.x;
  const uint eoff = a.is_dn ? em.w : em.z;
  const uint stream_bytes = 9u * 64u * r;
  const device uint8_t* blk_pay0 = pay + (size_t)eoff + (size_t)(tg.x * 2u) * (uint)NSTREAMS * (size_t)stream_bytes;
  const device uint8_t* blk_pay1 = blk_pay0 + (uint)NSTREAMS * (size_t)stream_bytes;

  const uint lid = sg * 32u + lane;
  if (lid < 16u) sh_xrow[lid] = ((int)lid < cnt) ? (a.is_dn ? (s0 + (int)lid) : (perm[s0 + (int)lid] / a.xdiv)) : 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  auto tA = tensor<threadgroup half, DT2, tensor_inline>(sh_X, DT2(64, 16));
  auto tW = tensor<threadgroup half, DT2, tensor_inline>(sh_W, DT2(64, 64));
  constexpr auto desc = matmul2d_descriptor(16, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;

  const uint K = (uint)(NSTREAMS * 576);
  for (uint st = 0u; st < (uint)NSTREAMS; st++) {
    const device uint8_t* sbuf0 = blk_pay0 + (size_t)st * (size_t)stream_bytes;
    const device uint8_t* sbuf1 = blk_pay1 + (size_t)st * (size_t)stream_bytes;
    uint prev0 = (sg == 0u) ? fv51_prev_init(sbuf0, r, lane) : 0u;
    uint prev1 = (sg == 0u) ? fv51_prev_init(sbuf1, r, lane) : 0u;
    for (uint step = 0u; step < 9u; step++) {
      fv51_decode_row64_q(sbuf0, r, step, sg, lane, prev0, cb128k, (threadgroup half4*)(sh_W + lane * 64u));
      fv51_decode_row64_q(sbuf1, r, step, sg, lane, prev1, cb128k, (threadgroup half4*)(sh_W + (32u + lane) * 64u));
      const uint k0 = st * 576u + step * 64u;
      for (uint m = lid; m < 256u; m += 128u) {
        uint tok = m >> 4u, col4 = m & 15u;
        half4 xv = ((int)tok < cnt)
                       ? ((const device half4*)(x_rot + (size_t)sh_xrow[tok] * K + k0))[col4]
                       : half4(0.h);
        ((threadgroup half4*)sh_X)[m] = xv;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      op.run(tA, tW, acc);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  const uint base_row = tg.x * 64u;
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    auto ix = acc.get_multidimensional_index(i);
    int nloc = (int)ix[0], tok = (int)ix[1];
    if (tok < cnt) {
      int src_row = (int)base_row + nloc;
      float scale = float(al[(size_t)e * (size_t)a.N + (size_t)src_row]);
      int dst_row = a.is_dn ? src_row : (src_row < a.I ? (2 * src_row) : (2 * (src_row - a.I) + 1));
      y[(size_t)(s0 + tok) * (size_t)a.N + (size_t)dst_row] = bfloat(acc[i] * scale);
    }
  }
}

kernel void fv51_moe_mm16_gu(const device uint8_t* pay [[buffer(0)]], const device half* al [[buffer(1)]],
                             const device uint4* meta [[buffer(2)]], const device half4* cb128k [[buffer(3)]],
                             const device half* x_rot [[buffer(4)]], const device int* perm [[buffer(5)]],
                             const device Fv51Tile* tiles [[buffer(6)]], const device int* ntiles [[buffer(7)]],
                             device bfloat* y [[buffer(8)]], constant Fv51MoeArgs& a [[buffer(9)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half sh_W[64 * 64];
  threadgroup half sh_X[16 * 64];
  threadgroup int sh_xrow[16];
  fv51_moe_mm16_impl<4>(pay, al, meta, cb128k, x_rot, perm, tiles, ntiles, y, a, tg, sg, lane, sh_W, sh_X, sh_xrow);
}

kernel void fv51_moe_mm16_dn(const device uint8_t* pay [[buffer(0)]], const device half* al [[buffer(1)]],
                             const device uint4* meta [[buffer(2)]], const device half4* cb128k [[buffer(3)]],
                             const device half* x_rot [[buffer(4)]], const device int* perm [[buffer(5)]],
                             const device Fv51Tile* tiles [[buffer(6)]], const device int* ntiles [[buffer(7)]],
                             device bfloat* y [[buffer(8)]], constant Fv51MoeArgs& a [[buffer(9)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half sh_W[64 * 64];
  threadgroup half sh_X[16 * 64];
  threadgroup int sh_xrow[16];
  fv51_moe_mm16_impl<2>(pay, al, meta, cb128k, x_rot, perm, tiles, ntiles, y, a, tg, sg, lane, sh_W, sh_X, sh_xrow);
}

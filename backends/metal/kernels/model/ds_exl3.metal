// EXL3 (exllamav3 trellis, mul1 codebook) linears for DeepSeek-V4.1 on Metal (lane ds-256, 15 Dec 2026): the Mia
// 1214 pack the DGX Spark serves. Port of backends/cuda/engine/src/ds_exl3.cu (same format, same arithmetic per value;
// see its header for the format). The linear: y = svh * H128( H128(x * suh) @ Wq ), H128 the normalised
// Walsh-Hadamard per 128-block, Wq fp16 decoded per 16x16 tile from a circular bitstream of 256 * bits bits.
//
// Kernels (all over a TILE LIST: uint4 (row0, expert, rows, 0), count in tcount[0]; rows <= X3_BM):
//   x3_had_in_hb    xh[row] = half(H128(x[rowmap[row]] * suh_e) / sqrt(128))       one simdgroup per (row, 128-block)
//   x3_mm_<hb>      part[row][n] = sum_k xh[row][k] Wq_e[k][n] (fp32)               one simdgroup per 16-column strip
//   x3_had_out      out[row] = bf16(svh_e * H128(part[row]) / sqrt(128))           one simdgroup per (row, 128-block)
//   x3_pair_tiles   decode steps: one tile per (row, expert) pair, rows 1
// Load time (dense linears folded to bf16, W_eff = diag(suh) H Wq H diag(svh), out x in):
//   x3_recon_f32_<hb>  Wq -> fp32 [K][N];  x3_fold_k  H along K (x suh);  x3_fold_n  H along N (x svh) -> bf16 [N][K]
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using X3DT2 = dextents<int32_t, 2>;

constant float X3_HAD_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)
constant int X3_BM = 8;                               // rows of a tile (the decode is shared by them)

// Bits [d, d + 16) of the 128-bit big-endian value hi:lo, 0 <= d <= 112.
inline uint x3_win16(ulong hi, ulong lo, int d) {
  const int s = 112 - d;
  const ulong v = s >= 64 ? (hi >> (s - 64)) : ((hi << (64 - s)) | (lo >> s));
  return uint(v) & 0xffffu;
}
// mul1: x = state * 0x83DCD12D, h = 1024 + (sum of x's 4 bytes) as fp16, value = fma_fp16(h, 0x1EEE, 0xC931).
inline half x3_mul1(uint s) {
  const uint x = s * 0x83DCD12Du;
  uint b = (x & 0x00ff00ffu) + ((x >> 8) & 0x00ff00ffu);  // the 4 bytes' sum in 2 adds (no carries: <= 510 a half)
  const uint h = 0x6400u + (b & 0xffffu) + (b >> 16);
  return fma(as_type<half>(ushort(h)), as_type<half>(ushort(0x1eee)), as_type<half>(ushort(0xc931)));
}
// Value j of a lane's 8 ends (j >> 1) HB + (j & 1) ceil(HB / 2) bits after value 0 (integer and half-integer rates).
template <int HB> inline int x3_off(int j) { return (j >> 1) * HB + (j & 1) * ((HB + 1) / 2); }
// This lane's 8 values of a tile. Value j sits at k row 2t + (j & 1) + 8 ((j >> 1) & 1), column g + 8 (j >> 2)
// (g = lane / 4, t = lane % 4): the CUDA m16n8k16 B-fragment order.
template <int HB> inline void x3_decode_lane(device const uint* tile, int lane, thread half (&v)[8]) {
  constexpr int W32 = 4 * HB, RING = 128 * HB;
  const int first = (4 * HB * lane + HB / 2 - 16 + RING) % RING;
  const int w0 = first >> 5, off = first & 31;
  const uint a = tile[w0], b = tile[(w0 + 1) % W32];
  const uint c = HB >= 5 ? tile[(w0 + 2) % W32] : 0u, d = HB >= 12 ? tile[(w0 + 3) % W32] : 0u;
  // (64-bit windows measured faster than 32-bit selects on M5 Ultra: 4.84 vs 6.38 ms for 384 decode pairs)
  const ulong hi = (ulong(a) << 32) | ulong(b), lo = (ulong(c) << 32) | ulong(d);
  if (x3_off<HB>(7) + 16 <= 64) {
    // one variable shift: the lane's 64 bits from `off`, then every window at a compile-time position in them
    const ulong al = off == 0 ? hi : (hi << off) | (lo >> (64 - off));
    for (int j = 0; j < 8; j++) v[j] = x3_mul1(uint(al >> (48 - x3_off<HB>(j))) & 0xffffu);
  } else {
    for (int j = 0; j < 8; j++) v[j] = x3_mul1(x3_win16(hi, lo, off + x3_off<HB>(j)));
  }
}

// Unnormalised Walsh-Hadamard of 128 values, 4 consecutive per lane (Sylvester / natural order), as fwht128.
inline void x3_fwht128(thread float (&v)[4], uint lane) {
  const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
  v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
  for (ushort m = 1; m < 32; m <<= 1)
    for (int j = 0; j < 4; j++) {
      const float o = simd_shuffle_xor(v[j], m);
      v[j] = (lane & m) ? o - v[j] : v[j] + o;
    }
}

struct X3InArgs { int K, ldx, max_tiles; };
// grid: threadgroups (K / 128, X3_BM, max_tiles) x 32 threads.
kernel void x3_had_in(device const bfloat* x [[buffer(0)]], device const int* rowmap [[buffer(1)]],
                      device const half* suh [[buffer(2)]], device half* xh [[buffer(3)]],
                      device const uint4* tiles [[buffer(4)]], device const uint* tcount [[buffer(5)]],
                      constant X3InArgs& p [[buffer(6)]], uint3 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  if (tg.z >= tcount[0]) return;
  const uint4 t = tiles[tg.z];
  if (tg.y >= t.z) return;
  const int row = int(t.x + tg.y), col = int(tg.x) * 128 + int(lane) * 4;
  device const bfloat* xr = x + (size_t)rowmap[row] * p.ldx + col;
  device const half* su = suh + (size_t)t.y * p.K + col;
  float v[4];
  for (int j = 0; j < 4; j++) v[j] = float(xr[j]) * float(su[j]);
  x3_fwht128(v, lane);
  device half* o = xh + (size_t)row * p.K + col;
  for (int j = 0; j < 4; j++) o[j] = half(v[j] * X3_HAD_SCALE);
}

struct X3MmArgs { int K, N; ulong estride; int ksplit; ulong pss; };  // estride: u32 words per expert; pss: floats per K-split partial
// grid: threadgroups (ceil(N / 64), max_tiles, ksplit) x 128 threads (4 simdgroups, one 16-column strip each); split
// z covers k tiles [z KT / ksplit, (z + 1) KT / ksplit) into partial z (summed in a fixed order by x3_had_out).
template <int HB>
[[kernel]] void x3_mm(device const half* xh [[buffer(0)]], device const uint* tr [[buffer(1)]],
                      device float* part [[buffer(2)]], device const uint4* tiles [[buffer(3)]],
                      device const uint* tcount [[buffer(4)]], constant X3MmArgs& p [[buffer(5)]],
                      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  if (tg.y >= tcount[0]) return;
  part += (size_t)tg.z * p.pss;
  const uint4 t = tiles[tg.y];
  const int NT = p.N / 16, KT = p.K / 16, tn = int(tg.x) * 4 + int(sg);
  if (tn >= NT) return;
  const int rows = min(int(t.z), X3_BM), g = int(lane) >> 2, q = int(lane) & 3;
  device const uint* w = tr + (size_t)t.y * p.estride + (size_t)tn * 4 * HB;
  device const half* xb = xh + (size_t)t.x * p.K + 2 * q;
  float a0[X3_BM], a1[X3_BM];
  for (int r = 0; r < X3_BM; r++) a0[r] = a1[r] = 0.f;
  const int k0 = int(tg.z) * KT / p.ksplit, k1 = (int(tg.z) + 1) * KT / p.ksplit;
  for (int kt = k0; kt < k1; kt++) {
    half v[8];
    x3_decode_lane<HB>(w + (size_t)kt * NT * 4 * HB, int(lane), v);
    for (int r = 0; r < rows; r++) {
      device const half* xr = xb + (size_t)r * p.K + kt * 16;
      const float x0 = float(xr[0]), x1 = float(xr[1]), x2 = float(xr[8]), x3 = float(xr[9]);
      a0[r] += x0 * float(v[0]) + x1 * float(v[1]) + x2 * float(v[2]) + x3 * float(v[3]);
      a1[r] += x0 * float(v[4]) + x1 * float(v[5]) + x2 * float(v[6]) + x3 * float(v[7]);
    }
  }
  for (int r = 0; r < rows; r++) {
    float s0 = a0[r], s1 = a1[r];
    s0 += simd_shuffle_xor(s0, 1); s0 += simd_shuffle_xor(s0, 2);
    s1 += simd_shuffle_xor(s1, 1); s1 += simd_shuffle_xor(s1, 2);
    if (q == 0) {
      device float* o = part + (size_t)(t.x + r) * p.N + tn * 16 + g;
      o[0] = s0; o[8] = s1;
    }
  }
}
#define X3_MM(HB) template [[host_name("x3_mm_" #HB)]] [[kernel]] void x3_mm<HB>(device const half*, device const uint*, \
    device float*, device const uint4*, device const uint*, constant X3MmArgs&, uint3, uint, uint);
X3_MM(4) X3_MM(5) X3_MM(6) X3_MM(8) X3_MM(10) X3_MM(12) X3_MM(16)

// Prefill: tiles of up to 64 rows of one expert (ds_a8_tiles BM 64). A threadgroup = 4 simdgroups, a 64-column strip;
// per stage of 4 k tiles (64 deep) each simdgroup decodes its 16 columns' 4 tiles into threadgroup memory, the rows'
// xh (64 x 64) are staged beside them, and each simdgroup multiplies its 16 rows x 64 columns on 8x8 simdgroup matrices
// (fp32 acc). One buffer holds Ws + Xs during the loop and the fp32 output tile after it.
// grid: threadgroups (ceil(N / 64), max_tiles) x 128.
template <int HB>
[[kernel]] void x3_mm64(device const half* xh [[buffer(0)]], device const uint* tr [[buffer(1)]],
                        device float* part [[buffer(2)]], device const uint4* tiles [[buffer(3)]],
                        device const uint* tcount [[buffer(4)]], constant X3MmArgs& p [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float buf[64 * 64];
  threadgroup half* Ws = (threadgroup half*)buf;  // [64 k][64 n]
  threadgroup half* Xs = Ws + 64 * 64;            // [64 rows][64 k]
  if (tg.y >= tcount[0]) return;
  const uint4 t = tiles[tg.y];
  const int NT = p.N / 16, KT = p.K / 16, tn = int(tg.x) * 4 + int(sg);
  const int rows = min(int(t.z), 64), g = int(lane) >> 2, q = int(lane) & 3;
  const bool live = tn < NT;
  device const uint* w = tr + (size_t)t.y * p.estride + (size_t)(live ? tn : 0) * 4 * HB;
  // each simdgroup owns its 16 columns for all rows; 8-row blocks past the tile's rows are skipped (work ~ rows)
  const int nrb = (rows + 7) / 8;
  // named accumulators (an indexed array spilled: 139 ms instead of ~15 at 32 rows an expert)
  simdgroup_float8x8 acc00 = simdgroup_float8x8(0.f), acc01 = simdgroup_float8x8(0.f), acc10 = simdgroup_float8x8(0.f), acc11 = simdgroup_float8x8(0.f), acc20 = simdgroup_float8x8(0.f), acc21 = simdgroup_float8x8(0.f), acc30 = simdgroup_float8x8(0.f), acc31 = simdgroup_float8x8(0.f), acc40 = simdgroup_float8x8(0.f), acc41 = simdgroup_float8x8(0.f), acc50 = simdgroup_float8x8(0.f), acc51 = simdgroup_float8x8(0.f), acc60 = simdgroup_float8x8(0.f), acc61 = simdgroup_float8x8(0.f), acc70 = simdgroup_float8x8(0.f), acc71 = simdgroup_float8x8(0.f);
  for (int kt0 = 0; kt0 < KT; kt0 += 4) {
    const int nk = min(4, KT - kt0);
    for (int u = 0; u < 4; u++) {
      half v[8];
      if (live && u < nk) x3_decode_lane<HB>(w + (size_t)(kt0 + u) * NT * 4 * HB, int(lane), v);
      else for (int j = 0; j < 8; j++) v[j] = 0.h;
      for (int j = 0; j < 8; j++)
        Ws[(u * 16 + 2 * q + (j & 1) + 8 * ((j >> 1) & 1)) * 64 + int(sg) * 16 + g + 8 * (j >> 2)] = v[j];
    }
    for (int i = int(tid); i < 64 * 16; i += 128) {  // 64 rows x 64 k as half4 (zero past the tile's rows / K)
      const int r = i >> 4, k4 = (i & 15) * 4;
      half4 x4 = half4(0.h);
      if (r >= nrb * 8) continue;
      if (r < rows && k4 < nk * 16) x4 = *(device const half4*)(xh + (size_t)(t.x + r) * p.K + kt0 * 16 + k4);
      *(threadgroup half4*)(Xs + r * 64 + k4) = x4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < nk * 16; kk += 8) {
      simdgroup_half8x8 a, b0, b1;
      simdgroup_load(b0, Ws + kk * 64 + int(sg) * 16, 64);
      simdgroup_load(b1, Ws + kk * 64 + int(sg) * 16 + 8, 64);
      if (nrb > 0) { simdgroup_load(a, Xs + 0 + kk, 64); simdgroup_multiply_accumulate(acc00, a, b0, acc00); simdgroup_multiply_accumulate(acc01, a, b1, acc01); }
      if (nrb > 1) { simdgroup_load(a, Xs + 512 + kk, 64); simdgroup_multiply_accumulate(acc10, a, b0, acc10); simdgroup_multiply_accumulate(acc11, a, b1, acc11); }
      if (nrb > 2) { simdgroup_load(a, Xs + 1024 + kk, 64); simdgroup_multiply_accumulate(acc20, a, b0, acc20); simdgroup_multiply_accumulate(acc21, a, b1, acc21); }
      if (nrb > 3) { simdgroup_load(a, Xs + 1536 + kk, 64); simdgroup_multiply_accumulate(acc30, a, b0, acc30); simdgroup_multiply_accumulate(acc31, a, b1, acc31); }
      if (nrb > 4) { simdgroup_load(a, Xs + 2048 + kk, 64); simdgroup_multiply_accumulate(acc40, a, b0, acc40); simdgroup_multiply_accumulate(acc41, a, b1, acc41); }
      if (nrb > 5) { simdgroup_load(a, Xs + 2560 + kk, 64); simdgroup_multiply_accumulate(acc50, a, b0, acc50); simdgroup_multiply_accumulate(acc51, a, b1, acc51); }
      if (nrb > 6) { simdgroup_load(a, Xs + 3072 + kk, 64); simdgroup_multiply_accumulate(acc60, a, b0, acc60); simdgroup_multiply_accumulate(acc61, a, b1, acc61); }
      if (nrb > 7) { simdgroup_load(a, Xs + 3584 + kk, 64); simdgroup_multiply_accumulate(acc70, a, b0, acc70); simdgroup_multiply_accumulate(acc71, a, b1, acc71); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (nrb > 0) { simdgroup_store(acc00, buf + 0 + int(sg) * 16, 64); simdgroup_store(acc01, buf + 0 + int(sg) * 16 + 8, 64); }
  if (nrb > 1) { simdgroup_store(acc10, buf + 512 + int(sg) * 16, 64); simdgroup_store(acc11, buf + 512 + int(sg) * 16 + 8, 64); }
  if (nrb > 2) { simdgroup_store(acc20, buf + 1024 + int(sg) * 16, 64); simdgroup_store(acc21, buf + 1024 + int(sg) * 16 + 8, 64); }
  if (nrb > 3) { simdgroup_store(acc30, buf + 1536 + int(sg) * 16, 64); simdgroup_store(acc31, buf + 1536 + int(sg) * 16 + 8, 64); }
  if (nrb > 4) { simdgroup_store(acc40, buf + 2048 + int(sg) * 16, 64); simdgroup_store(acc41, buf + 2048 + int(sg) * 16 + 8, 64); }
  if (nrb > 5) { simdgroup_store(acc50, buf + 2560 + int(sg) * 16, 64); simdgroup_store(acc51, buf + 2560 + int(sg) * 16 + 8, 64); }
  if (nrb > 6) { simdgroup_store(acc60, buf + 3072 + int(sg) * 16, 64); simdgroup_store(acc61, buf + 3072 + int(sg) * 16 + 8, 64); }
  if (nrb > 7) { simdgroup_store(acc70, buf + 3584 + int(sg) * 16, 64); simdgroup_store(acc71, buf + 3584 + int(sg) * 16 + 8, 64); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int n0 = int(tg.x) * 64;
  for (int i = int(tid); i < 64 * 16; i += 128) {
    const int r = i >> 4, n4 = (i & 15) * 4;
    if (r < rows && n0 + n4 < p.N) *(device float4*)(part + (size_t)(t.x + r) * p.N + n0 + n4) = *(threadgroup float4*)(buf + r * 64 + n4);
  }
}
// x3_mm64n: x3_mm64 on the neural accelerators (matmul2d, half x half -> float, NAX GPUs): the same staging (4 k tiles
// a stage, Ws [64 k][64 n], Xs [64 rows][64 k]); each simdgroup runs Xs[32 rows] x Ws[:, its 16 columns] for the
// first 32 rows and, if the tile has more, the next 32 (multiply-accumulate into cooperative tensors).
template <int HB>
[[kernel]] void x3_mm64n(device const half* xh [[buffer(0)]], device const uint* tr [[buffer(1)]],
                         device float* part [[buffer(2)]], device const uint4* tiles [[buffer(3)]],
                         device const uint* tcount [[buffer(4)]], constant X3MmArgs& p [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup half Ws[64 * 64];  // [64 k][64 n]
  threadgroup half Xs[64 * 64];  // [64 rows][64 k]
  if (tg.y >= tcount[0]) return;
  const uint4 t = tiles[tg.y];
  const int NT = p.N / 16, KT = p.K / 16, tn = int(tg.x) * 4 + int(sg);
  const int rows = min(int(t.z), 64), g = int(lane) >> 2, q = int(lane) & 3;
  const bool live = tn < NT, two = rows > 32;
  device const uint* w = tr + (size_t)t.y * p.estride + (size_t)(live ? tn : 0) * 4 * HB;
  constexpr auto desc = matmul2d_descriptor(32, 16, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;
  using TT = tensor<threadgroup half, X3DT2, tensor_inline>;
  auto acc0 = op.template get_destination_cooperative_tensor<TT, TT, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<TT, TT, float>();
  for (uint16_t i = 0; i < acc0.get_capacity(); ++i) { acc0[i] = 0; acc1[i] = 0; }
  for (int kt0 = 0; kt0 < KT; kt0 += 4) {
    const int nk = min(4, KT - kt0);
    for (int u = 0; u < 4; u++) {
      half v[8];
      if (live && u < nk) x3_decode_lane<HB>(w + (size_t)(kt0 + u) * NT * 4 * HB, int(lane), v);
      else for (int j = 0; j < 8; j++) v[j] = 0.h;
      for (int j = 0; j < 8; j++)
        Ws[(u * 16 + 2 * q + (j & 1) + 8 * ((j >> 1) & 1)) * 64 + int(sg) * 16 + g + 8 * (j >> 2)] = v[j];
    }
    for (int i = int(tid); i < 64 * 16; i += 128) {
      const int r = i >> 4, k4 = (i & 15) * 4;
      if (r >= (two ? 64 : 32)) continue;
      half4 x4 = half4(0.h);
      if (r < rows && k4 < nk * 16) x4 = *(device const half4*)(xh + (size_t)(t.x + r) * p.K + kt0 * 16 + k4);
      *(threadgroup half4*)(Xs + r * 64 + k4) = x4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TT mB(Ws + int(sg) * 16, X3DT2(16, 64), array<int32_t, 2>{1, 64});
    TT mA0(Xs, X3DT2(64, 32), array<int32_t, 2>{1, 64});
    op.run(mA0, mB, acc0);
    if (two) {
      TT mA1(Xs + 32 * 64, X3DT2(64, 32), array<int32_t, 2>{1, 64});
      op.run(mA1, mB, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const int n0 = int(tg.x) * 64 + int(sg) * 16;
  if (!live) return;
  for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
    if (!acc0.is_valid_element(i)) continue;
    auto ix = acc0.get_multidimensional_index(i);
    const int n = ix[0], m = ix[1];
    if (m < rows) part[(size_t)(t.x + m) * p.N + n0 + n] = acc0[i];
    if (two && m + 32 < rows) part[(size_t)(t.x + m + 32) * p.N + n0 + n] = acc1[i];
  }
}
#define X3_MM64N(HB) template [[host_name("x3_mm64n_" #HB)]] [[kernel]] void x3_mm64n<HB>(device const half*, device const uint*, \
    device float*, device const uint4*, device const uint*, constant X3MmArgs&, uint2, uint, uint, uint);
X3_MM64N(4) X3_MM64N(5) X3_MM64N(6) X3_MM64N(8) X3_MM64N(10) X3_MM64N(12) X3_MM64N(16)

#define X3_MM64(HB) template [[host_name("x3_mm64_" #HB)]] [[kernel]] void x3_mm64<HB>(device const half*, device const uint*, \
    device float*, device const uint4*, device const uint*, constant X3MmArgs&, uint2, uint, uint, uint);
X3_MM64(4) X3_MM64(5) X3_MM64(6) X3_MM64(8) X3_MM64(10) X3_MM64(12) X3_MM64(16)

struct X3OutArgs { int N, ldo, ksplit; ulong pss; };
// grid: threadgroups (N / 128, X3_BM, max_tiles) x 32 threads.
kernel void x3_had_out(device const float* part [[buffer(0)]], device const half* svh [[buffer(1)]],
                       device bfloat* out [[buffer(2)]], device const uint4* tiles [[buffer(3)]],
                       device const uint* tcount [[buffer(4)]], constant X3OutArgs& p [[buffer(5)]],
                       uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if (tg.z >= tcount[0]) return;
  const uint4 t = tiles[tg.z];
  if (tg.y >= t.z) return;
  const int row = int(t.x + tg.y), col = int(tg.x) * 128 + int(lane) * 4;
  float v[4] = {0.f, 0.f, 0.f, 0.f};
  for (int z = 0; z < p.ksplit; z++) {
    device const float* pr = part + (size_t)z * p.pss + (size_t)row * p.N + col;
    for (int j = 0; j < 4; j++) v[j] += pr[j];
  }
  x3_fwht128(v, lane);
  device const half* sv = svh + (size_t)t.y * p.N + col;
  device bfloat* o = out + (size_t)row * p.ldo + col;
  for (int j = 0; j < 4; j++) o[j] = bfloat(v[j] * X3_HAD_SCALE * float(sv[j]));
}

// Decode steps: tile p = (row p, expert rhs[p], 1 row).
kernel void x3_pair_tiles(device const int* rhs [[buffer(0)]], device uint4* tiles [[buffer(1)]],
                          device uint* tcount [[buffer(2)]], constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if ((int)i >= n) return;
  tiles[i] = uint4(i, uint(rhs[i]), 1u, 0u);
  if (i == 0) tcount[0] = uint(n);
}

// ------------------------------------------------------------------------------------------------- load-time fold
struct X3ReconArgs { int K, N; };
// one simdgroup per tile; grid threads ((K / 16) * (N / 16) * 32), threadgroup 256.
template <int HB>
[[kernel]] void x3_recon_f32(device const uint* tr [[buffer(0)]], device float* W [[buffer(1)]],
                             constant X3ReconArgs& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const uint lane = gid & 31u;
  const ulong tile = gid >> 5;
  const int NT = p.N / 16;
  if (tile >= (ulong)(p.K / 16) * NT) return;
  const int tk = int(tile / NT), tn = int(tile % NT), g = int(lane) >> 2, q = int(lane) & 3;
  half v[8];
  x3_decode_lane<HB>(tr + tile * 4 * HB, int(lane), v);
  device float* o = W + (size_t)(tk * 16) * p.N + tn * 16;
  for (int j = 0; j < 8; j++) o[(size_t)(2 * q + (j & 1) + 8 * ((j >> 1) & 1)) * p.N + g + 8 * (j >> 2)] = float(v[j]);
}
#define X3_RECON(HB) template [[host_name("x3_recon_f32_" #HB)]] [[kernel]] void x3_recon_f32<HB>(device const uint*, \
    device float*, constant X3ReconArgs&, uint);
X3_RECON(4) X3_RECON(5) X3_RECON(6) X3_RECON(8) X3_RECON(10) X3_RECON(12) X3_RECON(16)

// W [K][N] fp32: each column's 128-blocks along K -> H128 / sqrt(128), times suh[k]. threadgroups (N, K / 128) x 32.
kernel void x3_fold_k(device float* W [[buffer(0)]], device const half* suh [[buffer(1)]], constant X3ReconArgs& p [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int n = int(tg.x), k0 = int(tg.y) * 128 + int(lane) * 4;
  float v[4];
  for (int j = 0; j < 4; j++) v[j] = W[(size_t)(k0 + j) * p.N + n];
  x3_fwht128(v, lane);
  for (int j = 0; j < 4; j++) W[(size_t)(k0 + j) * p.N + n] = v[j] * X3_HAD_SCALE * float(suh[k0 + j]);
}
// each row's 128-blocks along N -> H128 / sqrt(128), times svh[n] -> out bf16 [N][K] (out x in, the engine's layout).
// threadgroups (N / 128, K) x 32.
kernel void x3_fold_n(device const float* W [[buffer(0)]], device const half* svh [[buffer(1)]], device bfloat* out [[buffer(2)]],
                      constant X3ReconArgs& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const int k = int(tg.y), n0 = int(tg.x) * 128 + int(lane) * 4;
  float v[4];
  for (int j = 0; j < 4; j++) v[j] = W[(size_t)k * p.N + n0 + j];
  x3_fwht128(v, lane);
  for (int j = 0; j < 4; j++) out[(size_t)(n0 + j) * p.K + k] = bfloat(v[j] * X3_HAD_SCALE * float(svh[n0 + j]));
}

// F16 -> BF16 / F32 at load (the 1214 EXL3 packs keep small linears and the router as F16).
kernel void x3_f16_to_bf16(device const half* a [[buffer(0)]], device bfloat* b [[buffer(1)]], constant uint& n [[buffer(2)]],
                           uint i [[thread_position_in_grid]]) {
  if (i < n) b[i] = bfloat(float(a[i]));
}

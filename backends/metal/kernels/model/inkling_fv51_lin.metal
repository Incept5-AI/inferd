// Native FV51MAC1 packed attention (NF4 g128, NF5 g64, EoRA, rot3072), 4-tier LM head, and 4-tier embed
// for Inkling 2 Mini / Neutrino-2 (Apache-2.0). Keeps the entire model in ~4.9 GB on GPU.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using DT2 = dextents<int32_t, 2>;

constant float kNF4[16] = {
    -2.7325895f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325895f,
};

constant half kNF4_h[16] = {
    half(-2.7325895f), half(-2.0690172f), half(-1.6180464f), half(-1.2562312f),
    half(-0.9423405f), half(-0.6567591f), half(-0.3880483f), half(-0.1283950f),
    half( 0.1283950f), half( 0.3880483f), half( 0.6567591f), half( 0.9423405f),
    half( 1.2562312f), half( 1.6180464f), half( 2.0690172f), half( 2.7325895f),
};

constant float kNF3[8] = {
    -2.1519456f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519456f,
};

constant half kNF5[32] = {
    as_type<half>((ushort)0xC286), as_type<half>((ushort)0xC162), as_type<half>((ushort)0xC0A3), as_type<half>((ushort)0xC00F),
    as_type<half>((ushort)0xBF27), as_type<half>((ushort)0xBE4F), as_type<half>((ushort)0xBD8D), as_type<half>((ushort)0xBCDA),
    as_type<half>((ushort)0xBC33), as_type<half>((ushort)0xBB2A), as_type<half>((ushort)0xB9FC), as_type<half>((ushort)0xB8D8),
    as_type<half>((ushort)0xB77A), as_type<half>((ushort)0xB54F), as_type<half>((ushort)0xB259), as_type<half>((ushort)0xAC39),
    as_type<half>((ushort)0x2C39), as_type<half>((ushort)0x3259), as_type<half>((ushort)0x354F), as_type<half>((ushort)0x377A),
    as_type<half>((ushort)0x38D8), as_type<half>((ushort)0x39FC), as_type<half>((ushort)0x3B2A), as_type<half>((ushort)0x3C33),
    as_type<half>((ushort)0x3CDA), as_type<half>((ushort)0x3D8D), as_type<half>((ushort)0x3E4F), as_type<half>((ushort)0x3F27),
    as_type<half>((ushort)0x400F), as_type<half>((ushort)0x40A3), as_type<half>((ushort)0x4162), as_type<half>((ushort)0x4286),
};

static inline uint fv51l_fshl(uint a, uint b, uint s) {
  return (a << s) | (b >> (32u - s));
}

// ---- Forward rotation for Wo: K = 3072 = 3 x 1024 (H1024 + Q[3,3] + sg) ----
// Grid (M, 1, 1), threads (256, 1, 1). Each thread holds 4 consecutive elements ->
// steps 1,2 in registers, steps 4..64 via simd_shuffle_xor, only 3 barriers for steps 128,256,512!
kernel void fv51_rot3072(const device bfloat* x [[buffer(0)]], const device float* Q [[buffer(1)]],
                         const device float* sg [[buffer(2)]], device half* out [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float4 smem[2][256];
  float4 vals[3];
  const device bfloat* xr = x + (size_t)row * 3072u;
  const float inv_sqrt_1024 = 0.03125f;  // 1/32
  const uint lane = tid & 31u;
  int cur = 0;
  for (int b = 0; b < 3; b++) {
    uint base = (uint)(b * 1024) + tid * 4u;
    float v0 = float(xr[base + 0u]) * sg[base + 0u];
    float v1 = float(xr[base + 1u]) * sg[base + 1u];
    float v2 = float(xr[base + 2u]) * sg[base + 2u];
    float v3 = float(xr[base + 3u]) * sg[base + 3u];
    // Step 1 & 2 in registers (H_4)
    float a0 = v0 + v1, a1 = v0 - v1, a2 = v2 + v3, a3 = v2 - v3;
    float4 v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
    // Steps 4, 8, 16, 32, 64 across the 32 lanes (H_32 on float4)
    for (uint s = 1u; s < 32u; s <<= 1) {
      float4 p = float4(simd_shuffle_xor(v.x, (ushort)s), simd_shuffle_xor(v.y, (ushort)s),
                        simd_shuffle_xor(v.z, (ushort)s), simd_shuffle_xor(v.w, (ushort)s));
      v = ((lane & s) == 0u) ? (v + p) : (p - v);
    }
    // Steps 128, 256, 512 across the 8 simdgroups (ping-pong smem, 3 barriers total)
    cur ^= 1;
    smem[cur][tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 32u; s < 256u; s <<= 1) {
      uint partner = tid ^ s;
      float4 p = smem[cur][partner];
      v = (tid < partner) ? (v + p) : (p - v);
      if ((s << 1) < 256u) {
        cur ^= 1;
        smem[cur][tid] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    vals[b] = v * inv_sqrt_1024;
  }
  device half* orow = out + (size_t)row * 3072u;
  for (int b = 0; b < 3; b++) {
    float4 acc = Q[b * 3 + 0] * vals[0] + Q[b * 3 + 1] * vals[1] + Q[b * 3 + 2] * vals[2];
    ((device half4*)(orow + (uint)(b * 1024) + tid * 4u))[0] = half4(acc);
  }
}

// ---- Packed NF4 g128 linear: pay [N/32, K/32, 32, 16] u8, sc [N/32, K/128, 32] half ----
struct Fv51LinArgs {
  int M;          // input rows
  int N;          // output rows (multiple of 32)
  int K;          // input cols (2304 or 3072)
  int out_stride; // output row stride (elements)
  int out_off;    // output column offset (elements)
};

// ---- Dedicated M=1 NF4 g128 decode GEMV with 8 simdgroups (2x MLP) + kNF4_h constant LUT + half4 FMA ----
// Grid (N/32, 1, 1), threads (32, 8, 1). K=2304 -> 9 ksteps/sg, K=3072 -> 12 ksteps/sg.
kernel void fv51_nf4_g128_m1(const device uint4* pay [[buffer(0)]], const device half* sc [[buffer(1)]],
                             const device half* x_rot [[buffer(2)]], device bfloat* y [[buffer(3)]],
                             constant Fv51LinArgs& a [[buffer(4)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[8 * 32];
  const uint ksteps = (uint)(a.K / 32);
  const uint ng = (uint)(a.K / 128);
  const uint ks_per_sg = ksteps / 8u;
  const uint ks0 = sg * ks_per_sg;
  const uint ks1 = ks0 + ks_per_sg;

  const device uint4* pb = pay + (size_t)tg.x * ksteps * 32u;
  const device half* sb = sc + (size_t)tg.x * ng * 32u;

  float acc = 0.f;
  uint cur_g = ks0 >> 2u;
  half4 s4 = half4(0.h);
  for (uint ks = ks0; ks < ks1; ks++) {
    uint g = ks >> 2u;
    if (g != cur_g) {
      float4 fv = float4(s4);
      acc = fma((fv.x + fv.y) + (fv.z + fv.w), float(sb[cur_g * 32u + lane]), acc);
      s4 = half4(0.h);
      cur_g = g;
    }
    const uint4 v = pb[ks * 32u + lane];
    const device half4* xr = (const device half4*)(x_rot + ks * 32u);
    const uint words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int wi = 0; wi < 4; wi++) {
      uint w = words[wi];
      half4 w0 = half4(kNF4_h[w & 15u], kNF4_h[(w >> 4u) & 15u], kNF4_h[(w >> 8u) & 15u], kNF4_h[(w >> 12u) & 15u]);
      half4 w1 = half4(kNF4_h[(w >> 16u) & 15u], kNF4_h[(w >> 20u) & 15u], kNF4_h[(w >> 24u) & 15u], kNF4_h[(w >> 28u) & 15u]);
      s4 = fma(w0, xr[wi * 2 + 0], s4);
      s4 = fma(w1, xr[wi * 2 + 1], s4);
    }
  }
  {
    float4 fv = float4(s4);
    acc = fma((fv.x + fv.y) + (fv.z + fv.w), float(sb[cur_g * 32u + lane]), acc);
  }
  red[sg * 32u + lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float sum = (red[lane] + red[32u + lane]) + (red[64u + lane] + red[96u + lane]) +
                (red[128u + lane] + red[160u + lane]) + (red[192u + lane] + red[224u + lane]);
    y[(size_t)(a.out_off + (int)(tg.x * 32u + lane))] = bfloat(sum);
  }
}

// ---- Dedicated M=1 NF5 g64 decode GEMV with half4 FMA ----
// Grid (N/32, 1, 1), threads (32, 4, 1).
kernel void fv51_nf5_g64_m1(const device uint8_t* pay [[buffer(0)]], const device half* sc [[buffer(1)]],
                            const device half* x_rot [[buffer(2)]], device bfloat* y [[buffer(3)]],
                            constant Fv51LinArgs& a [[buffer(4)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[4 * 32];
  const uint ng = (uint)(a.K / 64);
  const uint g_per_sg = ng / 4u;
  const uint g0 = sg * g_per_sg;
  const uint g1 = g0 + g_per_sg;

  const device uint8_t* pb = pay + (size_t)tg.x * ng * 1280u;
  const device half* sb = sc + (size_t)tg.x * ng * 32u;

  float acc = 0.f;
  for (uint g = g0; g < g1; g++) {
    const float scale = float(sb[g * 32u + lane]);
    const device uint8_t* pg = pb + (size_t)g * 1280u;
    const uint4 lo_a = ((const device uint4*)pg)[lane];
    const uint4 lo_b = ((const device uint4*)(pg + 512u))[lane];
    const uint2 hi = ((const device uint2*)(pg + 1024u))[lane];
    const uint lo_w[8] = {lo_a.x, lo_a.y, lo_a.z, lo_a.w, lo_b.x, lo_b.y, lo_b.z, lo_b.w};
    const device half4* xr = (const device half4*)(x_rot + g * 64u);
    half4 s4 = half4(0.h);
    for (int wi = 0; wi < 8; wi++) {
      uint w = lo_w[wi];
      uint hb = (wi < 4) ? (hi.x >> (uint)(wi * 8)) : (hi.y >> (uint)((wi - 4) * 8));
      half4 w0 = half4(
          kNF5[(w & 15u) | ((hb & 1u) << 4u)],
          kNF5[((w >> 4u) & 15u) | (((hb >> 1u) & 1u) << 4u)],
          kNF5[((w >> 8u) & 15u) | (((hb >> 2u) & 1u) << 4u)],
          kNF5[((w >> 12u) & 15u) | (((hb >> 3u) & 1u) << 4u)]);
      half4 w1 = half4(
          kNF5[((w >> 16u) & 15u) | (((hb >> 4u) & 1u) << 4u)],
          kNF5[((w >> 20u) & 15u) | (((hb >> 5u) & 1u) << 4u)],
          kNF5[((w >> 24u) & 15u) | (((hb >> 6u) & 1u) << 4u)],
          kNF5[((w >> 28u) & 15u) | (((hb >> 7u) & 1u) << 4u)]);
      s4 = fma(w0, xr[wi * 2 + 0], s4);
      s4 = fma(w1, xr[wi * 2 + 1], s4);
    }
    float4 fv = float4(s4);
    acc = fma((fv.x + fv.y) + (fv.z + fv.w), scale, acc);
  }
  red[sg * 32u + lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float sum = red[lane] + red[32u + lane] + red[64u + lane] + red[96u + lane];
    y[(size_t)(a.out_off + (int)(tg.x * 32u + lane))] = bfloat(sum);
  }
}

// ---- NAX matmul2d(64,64,64) NF4 g128 GEMM for prefill & large batches (M > 8) ----
// Grid (N/64, (M + 63) / 64, 1), threads (32, 4, 1). All 4 simdgroups decode sh_W[64x64] in parallel.
kernel void fv51_nf4_g128_mm(const device uint4* pay [[buffer(0)]], const device half* sc [[buffer(1)]],
                             const device half* x_rot [[buffer(2)]], device bfloat* y [[buffer(3)]],
                             constant Fv51LinArgs& a [[buffer(4)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half sh_W[64 * 64];
  threadgroup half sh_X[64 * 64];
  const uint lid = sg * 32u + lane;
  const int m0 = (int)tg.y * 64;
  const int cnt = min(64, a.M - m0);
  if (cnt <= 0) return;

  const uint ksteps = (uint)(a.K / 32);
  const uint ng = (uint)(a.K / 128);
  const uint blk = tg.x * 2u + (sg >> 1u);
  const uint ksub = sg & 1u;
  const device uint4* pb = pay + (size_t)blk * ksteps * 32u;
  const device half* sb = sc + (size_t)blk * ng * 32u;

  auto tA = tensor<threadgroup half, DT2, tensor_inline>(sh_X, DT2(64, 64));
  auto tW = tensor<threadgroup half, DT2, tensor_inline>(sh_W, DT2(64, 64));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;

  for (uint kb = 0u; kb < ksteps; kb += 2u) {
    uint ks = kb + ksub;
    half scale = sb[(ks >> 2u) * 32u + lane];
    uint4 v = pb[ks * 32u + lane];
    threadgroup half4* dst = (threadgroup half4*)(sh_W + ((sg >> 1u) * 32u + lane) * 64u + ksub * 32u);
    const uint words[4] = {v.x, v.y, v.z, v.w};
    for (int wi = 0; wi < 4; wi++) {
      uint w = words[wi];
      dst[wi * 2 + 0] = half4(kNF4_h[w & 15u], kNF4_h[(w >> 4u) & 15u], kNF4_h[(w >> 8u) & 15u], kNF4_h[(w >> 12u) & 15u]) * scale;
      dst[wi * 2 + 1] = half4(kNF4_h[(w >> 16u) & 15u], kNF4_h[(w >> 20u) & 15u], kNF4_h[(w >> 24u) & 15u], kNF4_h[(w >> 28u) & 15u]) * scale;
    }
    const uint k0 = kb * 32u;
    for (uint m = lid; m < 1024u; m += 128u) {
      uint tok = m >> 4u, col4 = m & 15u;
      half4 xv = ((int)tok < cnt) ? ((const device half4*)(x_rot + (size_t)(m0 + (int)tok) * (uint)a.K + k0))[col4] : half4(0.h);
      ((threadgroup half4*)sh_X)[m] = xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tA, tW, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int base_row = (int)(tg.x * 64u);
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    auto ix = acc.get_multidimensional_index(i);
    int nloc = (int)ix[0], tok = (int)ix[1];
    if (tok < cnt) {
      y[(size_t)(m0 + tok) * (size_t)a.out_stride + (size_t)(a.out_off + base_row + nloc)] = bfloat(acc[i]);
    }
  }
}

// ---- NAX matmul2d(64,64,64) NF5 g64 GEMM for prefill & large batches (M > 8) ----
// Grid (N/64, (M + 63) / 64, 1), threads (32, 4, 1). All 4 simdgroups decode sh_W[64x64] in parallel.
kernel void fv51_nf5_g64_mm(const device uint8_t* pay [[buffer(0)]], const device half* sc [[buffer(1)]],
                            const device half* x_rot [[buffer(2)]], device bfloat* y [[buffer(3)]],
                            constant Fv51LinArgs& a [[buffer(4)]],
                            uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half sh_W[64 * 64];
  threadgroup half sh_X[64 * 64];
  const uint lid = sg * 32u + lane;
  const int m0 = (int)tg.y * 64;
  const int cnt = min(64, a.M - m0);
  if (cnt <= 0) return;

  const uint ng = (uint)(a.K / 64);
  const uint blk = tg.x * 2u + (sg >> 1u);
  const uint ksub = sg & 1u;
  const device uint8_t* pb = pay + (size_t)blk * ng * 1280u;
  const device half* sb = sc + (size_t)blk * ng * 32u;

  auto tA = tensor<threadgroup half, DT2, tensor_inline>(sh_X, DT2(64, 64));
  auto tW = tensor<threadgroup half, DT2, tensor_inline>(sh_W, DT2(64, 64));
  constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;

  for (uint g = 0u; g < ng; g++) {
    half scale = sb[g * 32u + lane];
    const device uint8_t* pg = pb + (size_t)g * 1280u;
    uint4 lo = ((const device uint4*)(pg + ksub * 512u))[lane];
    uint hi = ((const device uint*)(pg + 1024u + ksub * 4u))[lane * 2u];
    threadgroup half4* dst = (threadgroup half4*)(sh_W + ((sg >> 1u) * 32u + lane) * 64u + ksub * 32u);
    const uint words[4] = {lo.x, lo.y, lo.z, lo.w};
    for (int wi = 0; wi < 4; wi++) {
      uint w = words[wi];
      uint hb = (hi >> (uint)(wi * 8)) & 0xFFu;
      dst[wi * 2 + 0] = half4(
          kNF5[(w & 15u) | ((hb & 1u) << 4u)],
          kNF5[((w >> 4u) & 15u) | (((hb >> 1u) & 1u) << 4u)],
          kNF5[((w >> 8u) & 15u) | (((hb >> 2u) & 1u) << 4u)],
          kNF5[((w >> 12u) & 15u) | (((hb >> 3u) & 1u) << 4u)]) * scale;
      dst[wi * 2 + 1] = half4(
          kNF5[((w >> 16u) & 15u) | (((hb >> 4u) & 1u) << 4u)],
          kNF5[((w >> 20u) & 15u) | (((hb >> 5u) & 1u) << 4u)],
          kNF5[((w >> 24u) & 15u) | (((hb >> 6u) & 1u) << 4u)],
          kNF5[((w >> 28u) & 15u) | (((hb >> 7u) & 1u) << 4u)]) * scale;
    }
    const uint k0 = g * 64u;
    for (uint m = lid; m < 1024u; m += 128u) {
      uint tok = m >> 4u, col4 = m & 15u;
      half4 xv = ((int)tok < cnt) ? ((const device half4*)(x_rot + (size_t)(m0 + (int)tok) * (uint)a.K + k0))[col4] : half4(0.h);
      ((threadgroup half4*)sh_X)[m] = xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tA, tW, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int base_row = (int)(tg.x * 64u);
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    auto ix = acc.get_multidimensional_index(i);
    int nloc = (int)ix[0], tok = (int)ix[1];
    if (tok < cnt) {
      y[(size_t)(m0 + tok) * (size_t)a.out_stride + (size_t)(a.out_off + base_row + nloc)] = bfloat(acc[i]);
    }
  }
}

// ---- Small-M NAX matmul2d(32,32,64) NF4 g128 GEMM for mid-size concurrency (9 <= M <= 32) ----
// Grid (N/32, (M + 31) / 32, 1), threads (32, 2, 1). 8 KB TG memory, 2x more TGs across GPU cores!
kernel void fv51_nf4_g128_mm32(const device uint4* pay [[buffer(0)]], const device half* sc [[buffer(1)]],
                               const device half* x_rot [[buffer(2)]], device bfloat* y [[buffer(3)]],
                               constant Fv51LinArgs& a [[buffer(4)]],
                               uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half sh_W[32 * 64];
  threadgroup half sh_X[32 * 64];
  const uint lid = sg * 32u + lane;
  const int m0 = (int)tg.y * 32;
  const int cnt = min(32, a.M - m0);
  if (cnt <= 0) return;

  const uint ksteps = (uint)(a.K / 32);
  const uint ng = (uint)(a.K / 128);
  const device uint4* pb = pay + (size_t)tg.x * ksteps * 32u;
  const device half* sb = sc + (size_t)tg.x * ng * 32u;

  auto tA = tensor<threadgroup half, DT2, tensor_inline>(sh_X, DT2(64, 32));
  auto tW = tensor<threadgroup half, DT2, tensor_inline>(sh_W, DT2(64, 32));
  constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<2>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;

  for (uint kb = 0u; kb < ksteps; kb += 2u) {
    uint ks = kb + sg;
    half scale = sb[(ks >> 2u) * 32u + lane];
    uint4 v = pb[ks * 32u + lane];
    threadgroup half4* dst = (threadgroup half4*)(sh_W + lane * 64u + sg * 32u);
    const uint words[4] = {v.x, v.y, v.z, v.w};
    for (int wi = 0; wi < 4; wi++) {
      uint w = words[wi];
      dst[wi * 2 + 0] = half4(kNF4_h[w & 15u], kNF4_h[(w >> 4u) & 15u], kNF4_h[(w >> 8u) & 15u], kNF4_h[(w >> 12u) & 15u]) * scale;
      dst[wi * 2 + 1] = half4(kNF4_h[(w >> 16u) & 15u], kNF4_h[(w >> 20u) & 15u], kNF4_h[(w >> 24u) & 15u], kNF4_h[(w >> 28u) & 15u]) * scale;
    }
    const uint k0 = kb * 32u;
    for (uint m = lid; m < 512u; m += 64u) {
      uint tok = m >> 4u, col4 = m & 15u;
      half4 xv = ((int)tok < cnt) ? ((const device half4*)(x_rot + (size_t)(m0 + (int)tok) * (uint)a.K + k0))[col4] : half4(0.h);
      ((threadgroup half4*)sh_X)[m] = xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tA, tW, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int base_row = (int)(tg.x * 32u);
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    auto ix = acc.get_multidimensional_index(i);
    int nloc = (int)ix[0], tok = (int)ix[1];
    if (tok < cnt) {
      y[(size_t)(m0 + tok) * (size_t)a.out_stride + (size_t)(a.out_off + base_row + nloc)] = bfloat(acc[i]);
    }
  }
}

// ---- Small-M NAX matmul2d(32,32,64) NF5 g64 GEMM for mid-size concurrency (9 <= M <= 32) ----
kernel void fv51_nf5_g64_mm32(const device uint8_t* pay [[buffer(0)]], const device half* sc [[buffer(1)]],
                              const device half* x_rot [[buffer(2)]], device bfloat* y [[buffer(3)]],
                              constant Fv51LinArgs& a [[buffer(4)]],
                              uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  threadgroup half sh_W[32 * 64];
  threadgroup half sh_X[32 * 64];
  const uint lid = sg * 32u + lane;
  const int m0 = (int)tg.y * 32;
  const int cnt = min(32, a.M - m0);
  if (cnt <= 0) return;

  const uint ng = (uint)(a.K / 64);
  const device uint8_t* pb = pay + (size_t)tg.x * ng * 1280u;
  const device half* sb = sc + (size_t)tg.x * ng * 32u;

  auto tA = tensor<threadgroup half, DT2, tensor_inline>(sh_X, DT2(64, 32));
  auto tW = tensor<threadgroup half, DT2, tensor_inline>(sh_W, DT2(64, 32));
  constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<2>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tW), float>();
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.f;

  for (uint g = 0u; g < ng; g++) {
    half scale = sb[g * 32u + lane];
    const device uint8_t* pg = pb + (size_t)g * 1280u;
    uint4 lo = ((const device uint4*)(pg + sg * 512u))[lane];
    uint hi = ((const device uint*)(pg + 1024u + sg * 4u))[lane * 2u];
    threadgroup half4* dst = (threadgroup half4*)(sh_W + lane * 64u + sg * 32u);
    const uint words[4] = {lo.x, lo.y, lo.z, lo.w};
    for (int wi = 0; wi < 4; wi++) {
      uint w = words[wi];
      uint hb = (hi >> (uint)(wi * 8)) & 0xFFu;
      dst[wi * 2 + 0] = half4(
          kNF5[(w & 15u) | ((hb & 1u) << 4u)],
          kNF5[((w >> 4u) & 15u) | (((hb >> 1u) & 1u) << 4u)],
          kNF5[((w >> 8u) & 15u) | (((hb >> 2u) & 1u) << 4u)],
          kNF5[((w >> 12u) & 15u) | (((hb >> 3u) & 1u) << 4u)]) * scale;
      dst[wi * 2 + 1] = half4(
          kNF5[((w >> 16u) & 15u) | (((hb >> 4u) & 1u) << 4u)],
          kNF5[((w >> 20u) & 15u) | (((hb >> 5u) & 1u) << 4u)],
          kNF5[((w >> 24u) & 15u) | (((hb >> 6u) & 1u) << 4u)],
          kNF5[((w >> 28u) & 15u) | (((hb >> 7u) & 1u) << 4u)]) * scale;
    }
    const uint k0 = g * 64u;
    for (uint m = lid; m < 512u; m += 64u) {
      uint tok = m >> 4u, col4 = m & 15u;
      half4 xv = ((int)tok < cnt) ? ((const device half4*)(x_rot + (size_t)(m0 + (int)tok) * (uint)a.K + k0))[col4] : half4(0.h);
      ((threadgroup half4*)sh_X)[m] = xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.run(tA, tW, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int base_row = (int)(tg.x * 32u);
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    auto ix = acc.get_multidimensional_index(i);
    int nloc = (int)ix[0], tok = (int)ix[1];
    if (tok < cnt) {
      y[(size_t)(m0 + tok) * (size_t)a.out_stride + (size_t)(a.out_off + base_row + nloc)] = bfloat(acc[i]);
    }
  }
}

// Grid (N/32, (M + 7) / 8, 1), threads (32, 4, 1).
// Decodes NF4 weights ONCE into half4, then FMAs across all 8 rows in registers (zero redundant LUT lookups, zero spills!).
kernel void fv51_nf4_g128_bf16(const device uint4* pay [[buffer(0)]], const device half* sc [[buffer(1)]],
                               const device half* x_rot [[buffer(2)]], device bfloat* y [[buffer(3)]],
                               constant Fv51LinArgs& a [[buffer(4)]],
                               uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[4 * 8 * 32];
  const int m0 = (int)tg.y * 8;
  const int cnt = min(8, a.M - m0);
  if (cnt <= 0) return;

  const uint ksteps = (uint)(a.K / 32);
  const uint ng = (uint)(a.K / 128);
  const uint ks_per_sg = ksteps / 4u;
  const uint ks0 = sg * ks_per_sg;
  const uint ks1 = ks0 + ks_per_sg;

  const device uint4* pb = pay + (size_t)tg.x * ksteps * 32u;
  const device half* sb = sc + (size_t)tg.x * ng * 32u;

  const device half4* xr_base[8];
#pragma unroll
  for (int c = 0; c < 8; c++) xr_base[c] = (const device half4*)(x_rot + (size_t)min(m0 + c, a.M - 1) * (uint)a.K);

  float acc[8];
  half4 s4[8];
#pragma unroll
  for (int c = 0; c < 8; c++) { acc[c] = 0.f; s4[c] = half4(0.h); }

  uint cur_g = ks0 >> 2u;
  for (uint ks = ks0; ks < ks1; ks++) {
    uint g = ks >> 2u;
    if (g != cur_g) {
      const float scale = float(sb[cur_g * 32u + lane]);
#pragma unroll
      for (int c = 0; c < 8; c++) {
        float4 fv = float4(s4[c]);
        acc[c] = fma((fv.x + fv.y) + (fv.z + fv.w), scale, acc[c]);
        s4[c] = half4(0.h);
      }
      cur_g = g;
    }
    const uint4 v = pb[ks * 32u + lane];
    const uint words[4] = {v.x, v.y, v.z, v.w};
    const uint col4 = ks * 8u;
#pragma unroll
    for (int wi = 0; wi < 4; wi++) {
      uint w = words[wi];
      half4 w0 = half4(kNF4_h[w & 15u], kNF4_h[(w >> 4u) & 15u], kNF4_h[(w >> 8u) & 15u], kNF4_h[(w >> 12u) & 15u]);
      half4 w1 = half4(kNF4_h[(w >> 16u) & 15u], kNF4_h[(w >> 20u) & 15u], kNF4_h[(w >> 24u) & 15u], kNF4_h[(w >> 28u) & 15u]);
#pragma unroll
      for (int c = 0; c < 8; c++) {
        const device half4* xr = xr_base[c] + col4 + (uint)(wi * 2);
        s4[c] = fma(w0, xr[0], s4[c]);
        s4[c] = fma(w1, xr[1], s4[c]);
      }
    }
  }
  {
    const float scale = float(sb[cur_g * 32u + lane]);
#pragma unroll
    for (int c = 0; c < 8; c++) {
      float4 fv = float4(s4[c]);
      acc[c] = fma((fv.x + fv.y) + (fv.z + fv.w), scale, acc[c]);
    }
  }

  for (int c = 0; c < cnt; c++) red[(sg * 8u + (uint)c) * 32u + lane] = acc[c];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int dst_row = (int)(tg.x * 32u + lane);
    for (int c = 0; c < cnt; c++) {
      float sum = red[(uint)c * 32u + lane] + red[(8u + (uint)c) * 32u + lane] +
                  red[(16u + (uint)c) * 32u + lane] + red[(24u + (uint)c) * 32u + lane];
      y[(size_t)(m0 + c) * (size_t)a.out_stride + (size_t)(a.out_off + dst_row)] = bfloat(sum);
    }
  }
}

// ---- Packed NF5 g64 linear (loop layers K/V): pay [N/32, K/64, 1280] u8, sc [N/32, K/64, 32] half ----
// Grid (N/32, (M + 7) / 8, 1), threads (32, 4, 1). Decodes NF5 weights ONCE into half4, FMAs across all 8 rows!
kernel void fv51_nf5_g64_bf16(const device uint8_t* pay [[buffer(0)]], const device half* sc [[buffer(1)]],
                              const device half* x_rot [[buffer(2)]], device bfloat* y [[buffer(3)]],
                              constant Fv51LinArgs& a [[buffer(4)]],
                              uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[4 * 8 * 32];
  const int m0 = (int)tg.y * 8;
  const int cnt = min(8, a.M - m0);
  if (cnt <= 0) return;

  const uint ng = (uint)(a.K / 64);
  const uint g_per_sg = ng / 4u;
  const uint g0 = sg * g_per_sg;
  const uint g1 = g0 + g_per_sg;

  const device uint8_t* pb = pay + (size_t)tg.x * ng * 1280u;
  const device half* sb = sc + (size_t)tg.x * ng * 32u;

  const device half4* xr_base[8];
#pragma unroll
  for (int c = 0; c < 8; c++) xr_base[c] = (const device half4*)(x_rot + (size_t)min(m0 + c, a.M - 1) * (uint)a.K);

  float acc[8];
#pragma unroll
  for (int c = 0; c < 8; c++) acc[c] = 0.f;

  for (uint g = g0; g < g1; g++) {
    const float scale = float(sb[g * 32u + lane]);
    const device uint8_t* pg = pb + (size_t)g * 1280u;
    const uint4 lo_a = ((const device uint4*)pg)[lane];
    const uint4 lo_b = ((const device uint4*)(pg + 512u))[lane];
    const uint2 hi = ((const device uint2*)(pg + 1024u))[lane];
    const uint lo_w[8] = {lo_a.x, lo_a.y, lo_a.z, lo_a.w, lo_b.x, lo_b.y, lo_b.z, lo_b.w};
    const uint col4 = g * 16u;
    half4 s4[8];
#pragma unroll
    for (int c = 0; c < 8; c++) s4[c] = half4(0.h);
#pragma unroll
    for (int wi = 0; wi < 8; wi++) {
      uint w = lo_w[wi];
      uint hb = (wi < 4) ? (hi.x >> (uint)(wi * 8)) : (hi.y >> (uint)((wi - 4) * 8));
      half4 w0 = half4(
          kNF5[(w & 15u) | ((hb & 1u) << 4u)],
          kNF5[((w >> 4u) & 15u) | (((hb >> 1u) & 1u) << 4u)],
          kNF5[((w >> 8u) & 15u) | (((hb >> 2u) & 1u) << 4u)],
          kNF5[((w >> 12u) & 15u) | (((hb >> 3u) & 1u) << 4u)]);
      half4 w1 = half4(
          kNF5[((w >> 16u) & 15u) | (((hb >> 4u) & 1u) << 4u)],
          kNF5[((w >> 20u) & 15u) | (((hb >> 5u) & 1u) << 4u)],
          kNF5[((w >> 24u) & 15u) | (((hb >> 6u) & 1u) << 4u)],
          kNF5[((w >> 28u) & 15u) | (((hb >> 7u) & 1u) << 4u)]);
#pragma unroll
      for (int c = 0; c < 8; c++) {
        const device half4* xr = xr_base[c] + col4 + (uint)(wi * 2);
        s4[c] = fma(w0, xr[0], s4[c]);
        s4[c] = fma(w1, xr[1], s4[c]);
      }
    }
#pragma unroll
    for (int c = 0; c < 8; c++) {
      float4 fv = float4(s4[c]);
      acc[c] = fma((fv.x + fv.y) + (fv.z + fv.w), scale, acc[c]);
    }
  }

  for (int c = 0; c < cnt; c++) red[(sg * 8u + (uint)c) * 32u + lane] = acc[c];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const int dst_row = (int)(tg.x * 32u + lane);
    for (int c = 0; c < cnt; c++) {
      float sum = red[(uint)c * 32u + lane] + red[(8u + (uint)c) * 32u + lane] +
                  red[(16u + (uint)c) * 32u + lane] + red[(24u + (uint)c) * 32u + lane];
      y[(size_t)(m0 + c) * (size_t)a.out_stride + (size_t)(a.out_off + dst_row)] = bfloat(sum);
    }
  }
}

// ---- Rank-32 EoRA adapter add: y[m, out_off + n] += A[n, 32] @ (B[32, K] @ x[m, K]) ----
// Pass 1: tmp[M, 32] = x[M, K] @ B[32, K]^T. Grid (M, 32, 1), threads (32, 1, 1) (1 simdgroup, vectorized bfloat4/half4, zero barriers).
kernel void fv51_eora_b(const device bfloat* x [[buffer(0)]], const device half* B [[buffer(1)]],
                        device float* tmp [[buffer(2)]], constant int& K [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint m = tg.x, r = tg.y;
  const uint k4 = (uint)K >> 2u;
  const device bfloat4* xr = (const device bfloat4*)(x + (size_t)m * (uint)K);
  const device half4* br = (const device half4*)(B + (size_t)r * (uint)K);
  float sum = 0.f;
  for (uint k = lane; k < k4; k += 32u) sum += dot(float4(xr[k]), float4(br[k]));
  float s = simd_sum(sum);
  if (lane == 0u) tmp[m * 32u + r] = s;
}

// Pass 2: y[m, out_off + n] += dot(A[n, 0..31], tmp[m, 0..31]). Grid (N/32, M, 1), threads (32, 1, 1).
kernel void fv51_eora_a_add(const device half* A [[buffer(0)]], const device float* tmp [[buffer(1)]],
                            device bfloat* y [[buffer(2)]], constant Fv51LinArgs& a [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 32u + lane;
  const uint m = tg.y;
  const device half4* ar = (const device half4*)(A + (size_t)n * 32u);
  const device float4* tr = (const device float4*)(tmp + (size_t)m * 32u);
  float sum = 0.f;
  for (int r = 0; r < 8; r++) sum += dot(float4(ar[r]), tr[r]);
  size_t off = (size_t)m * (size_t)a.out_stride + (size_t)(a.out_off + (int)n);
  y[off] = bfloat(float(y[off]) + sum);
}

// ---- Small unrotated bf16 linear (sink_proj 24 rows, sconv weight_proj 32 rows) ----
// Grid (N, M, 1), threads (64, 1, 1).
kernel void fv51_small_bf16(const device bfloat* x [[buffer(0)]], const device bfloat* W [[buffer(1)]],
                            device bfloat* y [[buffer(2)]], constant Fv51LinArgs& a [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint n = tg.x, m = tg.y;
  const device bfloat* xr = x + (size_t)m * (uint)a.K;
  const device bfloat* wr = W + (size_t)n * (uint)a.K;
  float sum = 0.f;
  for (uint k = tid; k < (uint)a.K; k += 64u) sum = fma(float(xr[k]), float(wr[k]), sum);
  float s = simd_sum(sum);
  threadgroup float sh[2];
  if ((tid & 31u) == 0u) sh[tid >> 5u] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) y[(size_t)m * (size_t)a.out_stride + (size_t)(a.out_off + (int)n)] = bfloat(sh[0] + sh[1]);
}

// ---- 4-tier native packed LM head -> logits[M, Vu] f32 ----
struct Fv51HeadArgs {
  int M;
  int Vu;
  int perm_off;
  int n_rows;
};

// t0: 58 uncompressed f16 rows (unrotated fin_b [M, 2304] bf16). Grid (n0, M, 1), threads (64, 1, 1).
kernel void fv51_head_t0(const device half* t0_w [[buffer(0)]], const device bfloat* x [[buffer(1)]],
                         const device uint* perm [[buffer(2)]], device float* logits [[buffer(3)]],
                         constant Fv51HeadArgs& a [[buffer(4)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const uint row = tg.x, m = tg.y;
  const device half* wr = t0_w + (size_t)row * 2304u;
  const device bfloat* xr = x + (size_t)m * 2304u;
  float sum = 0.f;
  for (uint k = tid; k < 2304u; k += 64u) sum = fma(float(wr[k]), float(xr[k]), sum);
  float s = simd_sum(sum);
  threadgroup float sh[2];
  if ((tid & 31u) == 0u) sh[tid >> 5u] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) logits[(size_t)m * (size_t)a.Vu + perm[(uint)a.perm_off + row]] = sh[0] + sh[1];
}

// t1: 32,768 NF4 g128 rows (rotated x_rot [M, 2304] half). Grid (n4/32, (M+7)/8, 1), threads (32, 4, 1).
kernel void fv51_head_t1_nf4(const device uint4* pay [[buffer(0)]], const device half* sc [[buffer(1)]],
                             const device half* x_rot [[buffer(2)]], const device uint* perm [[buffer(3)]],
                             device float* logits [[buffer(4)]], constant Fv51HeadArgs& a [[buffer(5)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[4 * 8 * 32];
  const int m0 = (int)tg.y * 8;
  const int cnt = min(8, a.M - m0);
  if (cnt <= 0) return;

  const uint ks0 = sg * 18u, ks1 = ks0 + 18u;
  const device uint4* pb = pay + (size_t)tg.x * 72u * 32u;
  const device half* sb = sc + (size_t)tg.x * 18u * 32u;

  float acc[8];
  for (int c = 0; c < 8; c++) acc[c] = 0.f;
  for (uint ks = ks0; ks < ks1; ks++) {
    const float scale = float(sb[(ks >> 2u) * 32u + lane]);
    const uint4 v = pb[ks * 32u + lane];
    const uint words[4] = {v.x, v.y, v.z, v.w};
    const uint col0 = ks * 32u;
    for (int c = 0; c < cnt; c++) {
      const device half4* xr = (const device half4*)(x_rot + (size_t)(m0 + c) * 2304u + col0);
      float s = 0.f;
      for (int wi = 0; wi < 4; wi++) {
        uint w = words[wi];
        float4 w0 = float4(kNF4[w & 15u], kNF4[(w >> 4u) & 15u], kNF4[(w >> 8u) & 15u], kNF4[(w >> 12u) & 15u]);
        float4 w1 = float4(kNF4[(w >> 16u) & 15u], kNF4[(w >> 20u) & 15u], kNF4[(w >> 24u) & 15u], kNF4[(w >> 28u) & 15u]);
        s += dot(w0, float4(xr[wi * 2 + 0])) + dot(w1, float4(xr[wi * 2 + 1]));
      }
      acc[c] = fma(s, scale, acc[c]);
    }
  }
  for (int c = 0; c < cnt; c++) red[(sg * 8u + (uint)c) * 32u + lane] = acc[c];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint tok = perm[(uint)a.perm_off + tg.x * 32u + lane];
    for (int c = 0; c < cnt; c++) {
      float sum = red[(uint)c * 32u + lane] + red[(8u + (uint)c) * 32u + lane] +
                  red[(16u + (uint)c) * 32u + lane] + red[(24u + (uint)c) * 32u + lane];
      logits[(size_t)(m0 + c) * (size_t)a.Vu + tok] = sum;
    }
  }
}

// t2: 65,536 NF3 bit-plane g128 rows (rotated x_rot [M, 2304] half). Grid (n3/32, (M+7)/8, 1), threads (32, 3, 1).
// 18 groups -> 6 groups/sg across 3 simdgroups.
kernel void fv51_head_t2_nf3(const device uint8_t* pay [[buffer(0)]], const device half* sc [[buffer(1)]],
                             const device half* x_rot [[buffer(2)]], const device uint* perm [[buffer(3)]],
                             device float* logits [[buffer(4)]], constant Fv51HeadArgs& a [[buffer(5)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[3 * 8 * 32];
  const int m0 = (int)tg.y * 8;
  const int cnt = min(8, a.M - m0);
  if (cnt <= 0) return;

  const uint g0 = sg * 6u, g1 = g0 + 6u;
  const device uint8_t* pb = pay + (size_t)tg.x * 18u * 1536u;
  const device half* sb = sc + (size_t)tg.x * 18u * 32u;

  float acc[8];
  for (int c = 0; c < 8; c++) acc[c] = 0.f;
  for (uint g = g0; g < g1; g++) {
    const float scale = float(sb[g * 32u + lane]);
    const device uint8_t* pg = pb + (size_t)g * 1536u;
    const uint4 lo_a = ((const device uint4*)pg)[lane];
    const uint4 lo_b = ((const device uint4*)(pg + 512u))[lane];
    const uint4 hi = ((const device uint4*)(pg + 1024u))[lane];
    const uint lo_w[8] = {lo_a.x, lo_a.y, lo_a.z, lo_a.w, lo_b.x, lo_b.y, lo_b.z, lo_b.w};
    const uint hi_w[4] = {hi.x, hi.y, hi.z, hi.w};
    const uint col0 = g * 128u;
    for (int c = 0; c < cnt; c++) {
      const device half4* xr = (const device half4*)(x_rot + (size_t)(m0 + c) * 2304u + col0);
      float s = 0.f;
      for (int wi = 0; wi < 8; wi++) {
        uint w = lo_w[wi];
        uint h16 = (hi_w[wi >> 1] >> (uint)((wi & 1) * 16)) & 0xFFFFu;
        for (int q = 0; q < 4; q++) {
          uint b8 = (w >> (uint)(q * 8)) & 0xFFu;
          uint h4 = (h16 >> (uint)(q * 4)) & 0xFu;
          float4 wv = float4(
              kNF3[(b8 & 3u) | ((h4 & 1u) << 2u)],
              kNF3[((b8 >> 2u) & 3u) | (((h4 >> 1u) & 1u) << 2u)],
              kNF3[((b8 >> 4u) & 3u) | (((h4 >> 2u) & 1u) << 2u)],
              kNF3[((b8 >> 6u) & 3u) | (((h4 >> 3u) & 1u) << 2u)]);
          s += dot(wv, float4(xr[wi * 4 + q]));
        }
      }
      acc[c] = fma(s, scale, acc[c]);
    }
  }
  for (int c = 0; c < cnt; c++) red[(sg * 8u + (uint)c) * 32u + lane] = acc[c];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint tok = perm[(uint)a.perm_off + tg.x * 32u + lane];
    for (int c = 0; c < cnt; c++) {
      float sum = red[(uint)c * 32u + lane] + red[(8u + (uint)c) * 32u + lane] + red[(16u + (uint)c) * 32u + lane];
      logits[(size_t)(m0 + c) * (size_t)a.Vu + tok] = sum;
    }
  }
}

// t3: 101,696 r=8 4-stream trellis rows (rotated x_rot [M, 2304] half). Grid (nt/32, (M+7)/8, 1), threads (32, 4, 1).
// Dedicated M==1 half4 FMA fast path + unrolled M<=8 half4 FMA path (zero stack spills!).
kernel void fv51_head_t3_hyb(const device uint4* pay [[buffer(0)]], const device half* al [[buffer(1)]],
                             const device half4* cb64 [[buffer(2)]], const device half* x_rot [[buffer(3)]],
                             const device uint* perm [[buffer(4)]], device float* logits [[buffer(5)]],
                             constant Fv51HeadArgs& a [[buffer(6)]],
                             uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[4 * 8 * 32];
  const int m0 = (int)tg.y * 8;
  const int cnt = min(8, a.M - m0);
  if (cnt <= 0) return;

  const device uint4* s8 = pay + ((size_t)tg.x * 4u + sg) * 9u * 32u;
  uint prev = s8[8u * 32u + lane].w;

  if (cnt == 1) {
    half4 acc = half4(0.h);
    const device half4* xbase = (const device half4*)(x_rot + (size_t)m0 * 2304u) + sg * 144u;
    for (uint step = 0u; step < 9u; step++) {
      uint4 v = s8[step * 32u + lane];
      const device half4* xr = xbase + step * 16u;
      acc = fma(cb64[fv51l_fshl(prev, v.x, 8u) & 0xFFFFu], xr[0], acc);
      acc = fma(cb64[(v.x >> 16u) & 0xFFFFu], xr[1], acc);
      acc = fma(cb64[(v.x >> 8u) & 0xFFFFu], xr[2], acc);
      acc = fma(cb64[v.x & 0xFFFFu], xr[3], acc);
      acc = fma(cb64[fv51l_fshl(v.x, v.y, 8u) & 0xFFFFu], xr[4], acc);
      acc = fma(cb64[(v.y >> 16u) & 0xFFFFu], xr[5], acc);
      acc = fma(cb64[(v.y >> 8u) & 0xFFFFu], xr[6], acc);
      acc = fma(cb64[v.y & 0xFFFFu], xr[7], acc);
      acc = fma(cb64[fv51l_fshl(v.y, v.z, 8u) & 0xFFFFu], xr[8], acc);
      acc = fma(cb64[(v.z >> 16u) & 0xFFFFu], xr[9], acc);
      acc = fma(cb64[(v.z >> 8u) & 0xFFFFu], xr[10], acc);
      acc = fma(cb64[v.z & 0xFFFFu], xr[11], acc);
      acc = fma(cb64[fv51l_fshl(v.z, v.w, 8u) & 0xFFFFu], xr[12], acc);
      acc = fma(cb64[(v.w >> 16u) & 0xFFFFu], xr[13], acc);
      acc = fma(cb64[(v.w >> 8u) & 0xFFFFu], xr[14], acc);
      acc = fma(cb64[v.w & 0xFFFFu], xr[15], acc);
      prev = v.w;
    }
    float4 fv = float4(acc);
    red[sg * 32u + lane] = (fv.x + fv.y) + (fv.z + fv.w);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint row = tg.x * 32u + lane;
      const float scale = float(al[row]);
      const uint tok = perm[(uint)a.perm_off + row];
      float sum = red[lane] + red[32u + lane] + red[64u + lane] + red[96u + lane];
      logits[(size_t)m0 * (size_t)a.Vu + tok] = sum * scale;
    }
    return;
  }

  const device half4* xr_base[8];
#pragma unroll
  for (int c = 0; c < 8; c++) xr_base[c] = (const device half4*)(x_rot + (size_t)min(m0 + c, a.M - 1) * 2304u) + sg * 144u;

  half4 acc[8];
#pragma unroll
  for (int c = 0; c < 8; c++) acc[c] = half4(0.h);

  for (uint step = 0u; step < 9u; step++) {
    uint4 v = s8[step * 32u + lane];
    const uint col0 = step * 16u;
    const uint w0 = v.x, w1 = v.y, w2 = v.z, w3 = v.w;
    const uint idx[16] = {
        fv51l_fshl(prev, w0, 8u), w0 >> 16u, w0 >> 8u, w0,
        fv51l_fshl(w0, w1, 8u),   w1 >> 16u, w1 >> 8u, w1,
        fv51l_fshl(w1, w2, 8u),   w2 >> 16u, w2 >> 8u, w2,
        fv51l_fshl(w2, w3, 8u),   w3 >> 16u, w3 >> 8u, w3};
    prev = w3;
#pragma unroll
    for (int g = 0; g < 4; g++) {
      half4 c0 = cb64[idx[g * 4 + 0] & 0xFFFFu], c1 = cb64[idx[g * 4 + 1] & 0xFFFFu];
      half4 c2 = cb64[idx[g * 4 + 2] & 0xFFFFu], c3 = cb64[idx[g * 4 + 3] & 0xFFFFu];
#pragma unroll
      for (int c = 0; c < 8; c++) {
        const device half4* xr = xr_base[c] + col0 + (uint)(g * 4);
        acc[c] = fma(c0, xr[0], acc[c]);
        acc[c] = fma(c1, xr[1], acc[c]);
        acc[c] = fma(c2, xr[2], acc[c]);
        acc[c] = fma(c3, xr[3], acc[c]);
      }
    }
  }
  for (int c = 0; c < cnt; c++) {
    float4 fv = float4(acc[c]);
    red[(sg * 8u + (uint)c) * 32u + lane] = (fv.x + fv.y) + (fv.z + fv.w);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint row = tg.x * 32u + lane;
    const float scale = float(al[row]);
    const uint tok = perm[(uint)a.perm_off + row];
    for (int c = 0; c < cnt; c++) {
      float sum = red[(uint)c * 32u + lane] + red[(8u + (uint)c) * 32u + lane] +
                  red[(16u + (uint)c) * 32u + lane] + red[(24u + (uint)c) * 32u + lane];
      logits[(size_t)(m0 + c) * (size_t)a.Vu + tok] = sum * scale;
    }
  }
}

// a8mx.metal: INT8-activation (A8) sorted gather GEMM for MXFP4 routed experts (DeepSeek V4.1 prefill).
//
// omlx_a8_gather_nax below is copied from oMLX 0.8.0 (omlx/patches/m5_gather_qmm_a8.py, _A8_HEADER_TEMPLATE, with the
// E2M1 pair table generated as there), and ds_mxfp8_to_int8 from _MXFP8_TO_INT8_SOURCE in the same file. Copyright 2025 oMLX contributors (https://github.com/jundot/omlx), Apache License 2.0
// (third_party/omlx/LICENSE; source and changes: third_party/omlx/README). Modified as described here.
// Changes: the EPI 1 epilogue uses plain float math instead of MLX's unary-op functors (never instantiated here);
// inferd's own stage-A quantizers, tile builder (from moe_sort's offsets) and kernel entry points follow the template.
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"

using namespace metal;
using namespace mlx::steel;

constant constexpr int kA8FragM = 16;
constant constexpr int kA8FragN = 32;
constant constexpr int kA8FragK = 16;
constant constexpr int kA8Elems = BaseNAXFrag::kElemsPerFrag;
constant constexpr int kA8Dest = 2 * kA8Elems;
constant constexpr int kA8Group = 64;
constant constexpr int kA8Steps = kA8Group / kA8FragK;

// Twice the E2M1 value of both nibbles of a byte as two INT8, low nibble in
// the low byte.
constant constexpr ushort kE2M1x2[256] = {0, 1, 2, 3, 4, 6, 8, 12, 0, 255, 254, 253, 252, 250, 248, 244, 256, 257, 258, 259, 260, 262, 264, 268, 256, 511, 510, 509, 508, 506, 504, 500, 512, 513, 514, 515, 516, 518, 520, 524, 512, 767, 766, 765, 764, 762, 760, 756, 768, 769, 770, 771, 772, 774, 776, 780, 768, 1023, 1022, 1021, 1020, 1018, 1016, 1012, 1024, 1025, 1026, 1027, 1028, 1030, 1032, 1036, 1024, 1279, 1278, 1277, 1276, 1274, 1272, 1268, 1536, 1537, 1538, 1539, 1540, 1542, 1544, 1548, 1536, 1791, 1790, 1789, 1788, 1786, 1784, 1780, 2048, 2049, 2050, 2051, 2052, 2054, 2056, 2060, 2048, 2303, 2302, 2301, 2300, 2298, 2296, 2292, 3072, 3073, 3074, 3075, 3076, 3078, 3080, 3084, 3072, 3327, 3326, 3325, 3324, 3322, 3320, 3316, 0, 1, 2, 3, 4, 6, 8, 12, 0, 255, 254, 253, 252, 250, 248, 244, 65280, 65281, 65282, 65283, 65284, 65286, 65288, 65292, 65280, 65535, 65534, 65533, 65532, 65530, 65528, 65524, 65024, 65025, 65026, 65027, 65028, 65030, 65032, 65036, 65024, 65279, 65278, 65277, 65276, 65274, 65272, 65268, 64768, 64769, 64770, 64771, 64772, 64774, 64776, 64780, 64768, 65023, 65022, 65021, 65020, 65018, 65016, 65012, 64512, 64513, 64514, 64515, 64516, 64518, 64520, 64524, 64512, 64767, 64766, 64765, 64764, 64762, 64760, 64756, 64000, 64001, 64002, 64003, 64004, 64006, 64008, 64012, 64000, 64255, 64254, 64253, 64252, 64250, 64248, 64244, 63488, 63489, 63490, 63491, 63492, 63494, 63496, 63500, 63488, 63743, 63742, 63741, 63740, 63738, 63736, 63732, 62464, 62465, 62466, 62467, 62468, 62470, 62472, 62476, 62464, 62719, 62718, 62717, 62716, 62714, 62712, 62708};

// One single-expert BM x BN output tile of a sorted routed projection, with
// the activation operand quantized to INT8.
//
// Grid: x = column tiles * 32 lanes, y = tile index * WN, z = BM / 32.
// tid.y indexes the tile list produced by omlx_gqmm_tile_scan. The activation
// rows of a tile are sorted rows row_start .. row_start + rows - 1; the kernel
// reads the token row rmap[r] of Qa/Sa/Ra in place, so no [M, K] copy of the
// activation exists.
//
// STAGED selects how the checkpoint's [E, N, G] scale/bias are read:
//   1  the threadgroup's 64 weight rows are staged once in threadgroup memory
//      as [group][local row] (G = SG, a multiple of 4, at most 64)
//   0  scalar loads straight from the checkpoint layout
//
// BITS 4 reads Qa in the Stage A v8 slot order (nibble pairs); BITS 2 and 3
// read it in checkpoint K order, decoding each lane's 16 consecutive codes.
// ACT 1: Sa holds one scale per GS64 group ([G, n_tok], like Ra) instead of
// one per row. SPLIT 1: gate and up are separate [E, N / 2, K] tensors (w and
// wu). EPI 2: the paired epilogue clamps at `limit` and runs the SwiGLU in
// float; RW 1 scales each sorted row by its route weight rw[m].
//
// FMT 1 (MXFP4) and 2 (INT8) read E8M0 scales [E, N, K / 32] (S = uint8_t,
// staged as [group][local row]) and no bias. Step t covers codes
// 32 (t >> 1) + 8 cx + 4 (t & 1) + j in checkpoint K order, so each step pair
// is one scale group with its own accumulator.
// EPI 3: the MiniMax SwiGLU-OAI in float -- gate and up times the expert's
// gsc / usc, gate clamped above and up to +-limit, then
// gate * sigmoid(alpha * gate) * (up + beta).
template <
    typename T,
    typename S,
    int FMT,
    int BITS,
    int WM,
    int WN,
    int EPI,
    int STAGED,
    int SG,
    int ACT,
    int SPLIT,
    int RW>
METAL_FUNC void omlx_a8_gather_nax(
    const device int8_t* qa,
    const device float* sa,
    const device short* ra,
    const device uint32_t* w,
    const device S* scales_in,
    const device S* biases_in,
    const device uint32_t* wu,
    const device S* su_in,
    const device S* bu_in,
    const device float* rw,
    const device float* gsc,
    const device float* usc,
    const device uint32_t* rmap,
    const device uint32_t* tiles,
    const uint32_t tile_count,
    const int N,
    const int K,
    const int n_tok,
    const float limit,
    const float alpha,
    const float beta,
    device T* out,
    threadgroup T* meta_s,
    threadgroup T* meta_b,
    threadgroup uchar* meta_e,
    uint3 tid,
    uint simd_gid,
    uint tl) {
  const device T* scales = reinterpret_cast<const device T*>(scales_in);
  const device T* biases = reinterpret_cast<const device T*>(biases_in);
  const device T* su = reinterpret_cast<const device T*>(su_in);
  const device T* bu = reinterpret_cast<const device T*>(bu_in);
  const device uchar* escales = reinterpret_cast<const device uchar*>(scales_in);
  const device uchar* esu = reinterpret_cast<const device uchar*>(su_in);
  // MXFP4 codes are twice the E2M1 value.
  constexpr float kWScale = FMT == 1 ? 0.5f : 1.0f;
  constexpr int TM = 2;
  constexpr int BM = TM * kA8FragM * WM;
  constexpr int BN = kA8FragN * WN;
  constexpr int words = (kA8Group * BITS) / 32;
  // EPI != 0: N holds each expert's gate rows followed by its up rows. A
  // 64-row weight tile pairs 32 gate with 32 up rows (the A16 epilogue's
  // pair_row): a simdgroup's two 16-column fragments are gate and up of the
  // same 16 output columns, so every lane holds both projections of its
  // elements and the SwiGLU runs on the accumulators, writing [M, N / 2].
  constexpr bool kPair = EPI != 0;
  constexpr bool kSplit = kPair && SPLIT != 0;
  const int half_n = N / 2;
  // Weight rows per expert in each tensor.
  const int rows_e = kSplit ? half_n : N;

  const int groups = K / kA8Group;

  const int tile_idx = int(tid.y);
  if (tile_idx >= int(tile_count)) {
    return;
  }
  const uint4 tile = *((const device uint4*)tiles + tile_idx);
  const int row_start = int(tile.x);
  const int expert = int(tile.y);
  const int tile_rows = int(tile.z);

  // Threadgroup layout is (32 lanes, WN column simdgroups, BM / 32 row
  // simdgroups), so the linear simdgroup index is row * WN + column -- the
  // convention gather_seg uses (tm = sgid / kWN, tn = sgid % kWN).
  const int sg_m = int(simd_gid) / WN;
  const int sg_n = int(simd_gid) % WN;
  const int row_base = sg_m * (TM * kA8FragM);
  // Plain: the simdgroup's 32 weight/output columns. Paired: its 16 output
  // columns (the weight rows are col_base + {0, half_n}).
  const int col_base = kPair ? int(tid.x) * kA8FragN + sg_n * kA8FragM
                             : int(tid.x) * BN + sg_n * kA8FragN;
  // Weight-row distance between the two fragments.
  const int frag_n = kPair ? half_n : kA8FragM;

  const short2 coord = BaseNAXFrag::get_coord();
  const int cx = int(coord.x) >> 2;

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      kA8FragM,
      kA8FragN,
      kA8FragK,
      /* transpose_left = */ false,
      /* transpose_right = */ true,
      /* relaxed_precision = */ false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = mpp::tensor_ops::matmul2d_descriptor(
      kA8FragM,
      kA8FragN,
      kA8FragK,
      false,
      true,
      false,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply);

  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
  mpp::tensor_ops::matmul2d<desc_set, metal::execution_simdgroup> op_set;

  auto ct_a =
      op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b =
      op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>,
      metal::remove_addrspace_t<decltype(ct_b)>,
      int32_t>();

  float Cf[TM][kA8Dest];
  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < TM; ++i) {
    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < kA8Dest; ++e) {
      Cf[i][e] = 0.0f;
    }
  }

  const int w_row = groups * words;
  const int n_lane = col_base + int(coord.y);
  const size_t w_exp = size_t(expert) * size_t(rows_e) * size_t(w_row);
  const device uint32_t* wbase = w + w_exp + size_t(n_lane) * size_t(w_row);
  const int w_stride8 = 8 * w_row;
  // The second fragment's rows: the up tensor's same rows, or frag_n rows on.
  const device uint32_t* wbase1 = kSplit
      ? wu + w_exp + size_t(n_lane) * size_t(w_row)
      : wbase + size_t(frag_n) * size_t(w_row);

  // The checkpoint layout: one expert's scale/bias are rows_e rows of G values.
  const size_t m_exp = size_t(expert) * size_t(groups) * size_t(rows_e);
  const device T* s_exp = scales + m_exp;
  const device T* b_exp = biases + m_exp;
  const device T* su_exp = kSplit ? su + m_exp : s_exp;
  const device T* bu_exp = kSplit ? bu + m_exp : b_exp;

  const int n_run0 = col_base + int(coord.x);

  if (STAGED && FMT != 0) {
    // The tile's 64 rows of E8M0 scales, four groups per load.
    constexpr int kThreads = WM * WN * 32;
    const int q4 = (2 * groups) / 4;
    const int total = 64 * q4;
    const size_t e_exp = size_t(expert) * size_t(2 * groups) * size_t(rows_e);
    const device uint32_t* s4 =
        reinterpret_cast<const device uint32_t*>(escales + e_exp);
    const device uint32_t* su4 =
        reinterpret_cast<const device uint32_t*>((kSplit ? esu : escales) + e_exp);
    for (int e = int(tl); e < total; e += kThreads) {
      const int lr = e / q4;
      const int c = e - lr * q4;
      const bool up_row = kPair && lr >= 32;
      const int wr = kPair
          ? (up_row ? (kSplit ? 0 : half_n) + int(tid.x) * 32 + (lr - 32)
                    : int(tid.x) * 32 + lr)
          : int(tid.x) * BN + lr;
      const size_t at = size_t(wr) * size_t(q4) + size_t(c);
      const uchar4 b = as_type<uchar4>((kSplit && up_row) ? su4[at] : s4[at]);
      STEEL_PRAGMA_UNROLL
      for (int k = 0; k < 4; ++k) {
        meta_e[(c * 4 + k) * 64 + lr] = b[k];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (STAGED && FMT == 0) {
    // Stage the 64 weight rows of this tile (rows are contiguous [G] runs in
    // the checkpoint layout) as [group][local row]. Local rows: paired = 32
    // gate rows then 32 up rows; plain = 64 consecutive rows.
    constexpr int kThreads = WM * WN * 32;
    constexpr int kU = 4;
    const int q4 = groups / 4;
    const int total = 64 * q4;
    const device uint2* s4 = reinterpret_cast<const device uint2*>(s_exp);
    const device uint2* b4 = reinterpret_cast<const device uint2*>(b_exp);
    const device uint2* su4 = reinterpret_cast<const device uint2*>(su_exp);
    const device uint2* bu4 = reinterpret_cast<const device uint2*>(bu_exp);
    for (int e0 = int(tl); e0 < total; e0 += kThreads * kU) {
      uint2 vs[kU];
      uint2 vb[kU];
      STEEL_PRAGMA_UNROLL
      for (int u = 0; u < kU; ++u) {
        const int e = e0 + u * kThreads;
        if (e < total) {
          const int lr = e / q4;
          const int c = e - lr * q4;
          const bool up_row = kPair && lr >= 32;
          const int wr = kPair
              ? (up_row ? (kSplit ? 0 : half_n) + int(tid.x) * 32 + (lr - 32)
                        : int(tid.x) * 32 + lr)
              : int(tid.x) * BN + lr;
          const size_t at = size_t(wr) * size_t(q4) + size_t(c);
          vs[u] = (kSplit && up_row) ? su4[at] : s4[at];
          vb[u] = (kSplit && up_row) ? bu4[at] : b4[at];
        }
      }
      STEEL_PRAGMA_UNROLL
      for (int u = 0; u < kU; ++u) {
        const int e = e0 + u * kThreads;
        if (e < total) {
          const int lr = e / q4;
          const int c = e - lr * q4;
          const vec<T, 4> a = as_type<vec<T, 4>>(vs[u]);
          const vec<T, 4> b = as_type<vec<T, 4>>(vb[u]);
          STEEL_PRAGMA_UNROLL
          for (int k = 0; k < 4; ++k) {
            meta_s[(c * 4 + k) * 64 + lr] = a[k];
            meta_b[(c * 4 + k) * 64 + lr] = b[k];
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // A row simdgroup past the tile's rows has nothing to store; no barrier
  // follows the staging.
  if (row_base >= tile_rows) {
    return;
  }
  // Local-row base of this lane's columns in the staged tile.
  const int lr0 = (kPair ? sg_n * kA8FragM : sg_n * kA8FragN) + int(coord.x);
  const int lr_h = kPair ? 32 : kA8FragM;

  // Token row of each (row fragment, row half) this lane touches: constant
  // over the K loop, so the row map is read once per tile, not per group.
  int mt_row[TM][2];
  STEEL_PRAGMA_UNROLL
  for (int i = 0; i < TM; ++i) {
    STEEL_PRAGMA_UNROLL
    for (int r = 0; r < 2; ++r) {
      const int ms = min(
          row_base + i * kA8FragM + r * 8 + int(coord.y), tile_rows - 1);
      mt_row[i][r] = int(rmap[row_start + ms]);
    }
  }

  if (FMT != 0) {
    for (int g = 0; g < groups; ++g) {
      // The lane's codes of scale groups 2g and 2g + 1: 8 codes each, one
      // word of nibbles (MXFP4) or two words of bytes (INT8).
      uint2 wv[4][2];
      STEEL_PRAGMA_UNROLL
      for (int q = 0; q < 4; ++q) {
        const device uint32_t* wr = ((q >> 1) ? wbase1 : wbase) +
            (q & 1) * w_stride8 + size_t(g) * words;
        STEEL_PRAGMA_UNROLL
        for (int h = 0; h < 2; ++h) {
          wv[q][h] = FMT == 1
              ? uint2(wr[4 * h + cx], 0u)
              : reinterpret_cast<const device uint2*>(wr)[4 * h + cx];
        }
      }

      STEEL_PRAGMA_UNROLL
      for (int t = 0; t < kA8Steps; ++t) {
        const int h = t >> 1;
        const int o = t & 1;
        STEEL_PRAGMA_UNROLL
        for (int q = 0; q < 4; ++q) {
          const int base = (q >> 1) * kA8Elems + (q & 1) * 4;
          uint32_t word;
          if (FMT == 1) {
            const uint32_t n16 = (wv[q][h].x >> (16 * o)) & 0xffffu;
            word = uint32_t(kE2M1x2[n16 & 0xffu]) |
                (uint32_t(kE2M1x2[n16 >> 8]) << 16);
          } else {
            word = o ? wv[q][h].y : wv[q][h].x;
          }
          const char4 quad = as_type<char4>(word);
          ct_b[base + 0] = quad.x;
          ct_b[base + 1] = quad.y;
          ct_b[base + 2] = quad.z;
          ct_b[base + 3] = quad.w;
        }

        STEEL_PRAGMA_UNROLL
        for (int hf = 0; hf < 2; ++hf) {
          STEEL_PRAGMA_UNROLL
          for (int r = 0; r < 2; ++r) {
            const int mt = mt_row[hf][r];
            const char4 quad = as_type<char4>(
                *reinterpret_cast<const device uint32_t*>(
                    qa + size_t(mt) * size_t(K) + size_t(g) * kA8Group +
                    size_t(h) * 32 + size_t(cx) * 8 + size_t(o) * 4));
            ct_a[r * 4 + 0] = quad.x;
            ct_a[r * 4 + 1] = quad.y;
            ct_a[r * 4 + 2] = quad.z;
            ct_a[r * 4 + 3] = quad.w;
          }
          if (o == 0) {
            if (hf == 0) {
              op_set.run(ct_a, ct_b, acc0);
            } else {
              op_set.run(ct_a, ct_b, acc1);
            }
          } else {
            if (hf == 0) {
              op.run(ct_a, ct_b, acc0);
            } else {
              op.run(ct_a, ct_b, acc1);
            }
          }
        }

        if (o == 1) {
          const int sg32 = 2 * g + h;
          uchar4 ev[2];
          STEEL_PRAGMA_UNROLL
          for (int h2 = 0; h2 < 2; ++h2) {
            ev[h2] = *reinterpret_cast<const threadgroup uchar4*>(
                meta_e + sg32 * 64 + lr0 + h2 * lr_h);
          }
          float s_g[TM][2];
          STEEL_PRAGMA_UNROLL
          for (int i = 0; i < TM; ++i) {
            STEEL_PRAGMA_UNROLL
            for (int r = 0; r < 2; ++r) {
              s_g[i][r] = ACT
                  ? sa[size_t(g) * size_t(n_tok) + size_t(mt_row[i][r])]
                  : 1.0f;
            }
          }
          STEEL_PRAGMA_UNROLL
          for (int e = 0; e < kA8Dest; ++e) {
            const int r = ((e & 7) >> 2);
            const float swc = as_type<float>(uint(ev[e >> 3][e & 3]) << 23);
            Cf[0][e] = metal::fma(swc * s_g[0][r], float(acc0[e]), Cf[0][e]);
            Cf[1][e] = metal::fma(swc * s_g[1][r], float(acc1[e]), Cf[1][e]);
          }
        }
      }
    }
  }

  for (int g = 0; FMT == 0 && g < groups; ++g) {
    // BITS 4: two words of nibbles in v8 slot order. BITS 2 / 3: the lane's 16
    // consecutive codes k = 16 cx .. 16 cx + 15, right-aligned in 64 bits.
    uint2 wg[4];
    ulong wl[4];
    STEEL_PRAGMA_UNROLL
    for (int q = 0; q < 4; ++q) {
      const device uint32_t* wr =
          ((q >> 1) ? wbase1 : wbase) + (q & 1) * w_stride8 + size_t(g) * words;
      if (BITS == 4) {
        wg[q] = reinterpret_cast<const device uint2*>(wr)[cx];
      } else if (BITS == 2) {
        wl[q] = ulong(wr[cx]);
      } else {
        const int bit = 48 * cx;
        const ulong pair =
            ulong(wr[bit >> 5]) | (ulong(wr[(bit >> 5) + 1]) << 32);
        wl[q] = pair >> (bit & 31);
      }
    }

    STEEL_PRAGMA_UNROLL
    for (int t = 0; t < kA8Steps; ++t) {
      STEEL_PRAGMA_UNROLL
      for (int q = 0; q < 4; ++q) {
        const int base = (q >> 1) * kA8Elems + (q & 1) * 4;
        if (BITS == 4) {
          const uint32_t word = wg[q][t >> 1];
          const char4 quad = as_type<char4>(
              ((t & 1) ? (word >> 4) : word) & 0x0f0f0f0fu);
          ct_b[base + 0] = quad.x;
          ct_b[base + 1] = quad.y;
          ct_b[base + 2] = quad.z;
          ct_b[base + 3] = quad.w;
        } else {
          constexpr ulong mask = (1ul << BITS) - 1ul;
          STEEL_PRAGMA_UNROLL
          for (int j = 0; j < 4; ++j) {
            ct_b[base + j] =
                int8_t((wl[q] >> (BITS * (4 * t + j))) & mask);
          }
        }
      }

      STEEL_PRAGMA_UNROLL
      for (int hf = 0; hf < 2; ++hf) {
        STEEL_PRAGMA_UNROLL
        for (int r = 0; r < 2; ++r) {
          const int mt = mt_row[hf][r];
          const char4 quad = as_type<char4>(
              *reinterpret_cast<const device uint32_t*>(
                  qa + size_t(mt) * size_t(K) + size_t(g) * kA8Group +
                  size_t(cx) * 16 + size_t(t) * 4));
          ct_a[r * 4 + 0] = quad.x;
          ct_a[r * 4 + 1] = quad.y;
          ct_a[r * 4 + 2] = quad.z;
          ct_a[r * 4 + 3] = quad.w;
        }
        if (t == 0) {
          if (hf == 0) {
            op_set.run(ct_a, ct_b, acc0);
          } else {
            op_set.run(ct_a, ct_b, acc1);
          }
        } else {
          if (hf == 0) {
            op.run(ct_a, ct_b, acc0);
          } else {
            op.run(ct_a, ct_b, acc1);
          }
        }
      }
    }

    // GS64 scale / bias of this group for the lane's four columns, per
    // fragment half.
    vec<T, 4> sv[2];
    vec<T, 4> bv[2];
    if (STAGED) {
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        sv[h] = *reinterpret_cast<const threadgroup vec<T, 4>*>(
            meta_s + g * 64 + lr0 + h * lr_h);
        bv[h] = *reinterpret_cast<const threadgroup vec<T, 4>*>(
            meta_b + g * 64 + lr0 + h * lr_h);
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (int h = 0; h < 2; ++h) {
        const bool up_t = kSplit && h != 0;
        const size_t n0 = size_t(n_run0 + (up_t ? 0 : h * frag_n));
        const device T* sp = up_t ? su_exp : s_exp;
        const device T* bp = up_t ? bu_exp : b_exp;
        STEEL_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
          sv[h][j] = sp[(n0 + j) * size_t(groups) + size_t(g)];
          bv[h][j] = bp[(n0 + j) * size_t(groups) + size_t(g)];
        }
      }
    }

    // Per (row fragment, row half): the activation group scale (1 for row
    // scaling, applied in the epilogue instead) and its product with Ra.
    float s_g[TM][2];
    float r_g[TM][2];
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int r = 0; r < 2; ++r) {
        const size_t at = size_t(g) * size_t(n_tok) + size_t(mt_row[i][r]);
        s_g[i][r] = ACT ? sa[at] : 1.0f;
        r_g[i][r] = float(ra[at]) * s_g[i][r];
      }
    }

    STEEL_PRAGMA_UNROLL
    for (int e = 0; e < kA8Dest; ++e) {
      const int r = ((e & 7) >> 2);
      const float swc = float(sv[e >> 3][e & 3]);
      const float bwc = float(bv[e >> 3][e & 3]);
      Cf[0][e] = metal::fma(
          swc * s_g[0][r], float(acc0[e]), metal::fma(bwc, r_g[0][r], Cf[0][e]));
      Cf[1][e] = metal::fma(
          swc * s_g[1][r], float(acc1[e]), metal::fma(bwc, r_g[1][r], Cf[1][e]));
    }
  }

  if (kPair) {
    // Gate is element e of fragment 0 and up element e of fragment 1 (e + 8).
    // EPI 1: each is rounded to T exactly as the plain store rounds it, then
    // the unfused path's activation runs op for op in T (MLX's Sigmoid and
    // Multiply, as in the A16 epilogue): silu(gate) * up.
    // EPI 2: the DeepSeek V4.1 activation in float -- gate clamped above and
    // up clamped to +-limit (limit 0: none), silu(gate) * up, times rw[m].
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int e = 0; e < kA8Elems; ++e) {
        const int r = e >> 2;
        const int ms = row_base + i * kA8FragM + int(coord.y) + r * 8;
        if (ms < tile_rows) {
          const int n = col_base + int(coord.x) + (e & 3);
          const int m = row_start + ms;
          const float sc = (ACT ? 1.0f : sa[mt_row[i][r]]) * kWScale;
          if (EPI == 3) {
            float g = sc * Cf[i][e] * gsc[expert];
            float u = sc * Cf[i][e + kA8Elems] * usc[expert];
            if (limit != 0.0f) {
              g = metal::min(g, limit);
              u = metal::clamp(u, -limit, limit);
            }
            const float z = alpha * g;
            const float neg = 1.0f / (1.0f + metal::precise::exp(metal::abs(z)));
            float v = g * (z < 0.0f ? neg : 1.0f - neg) * (u + beta);
            if (RW) {
              v *= rw[m];
            }
            out[size_t(m) * size_t(half_n) + size_t(n)] = static_cast<T>(v);
          } else if (EPI == 2) {
            float g = sc * Cf[i][e];
            float u = sc * Cf[i][e + kA8Elems];
            if (limit != 0.0f) {
              g = metal::min(g, limit);
              u = metal::clamp(u, -limit, limit);
            }
            const float neg = 1.0f / (1.0f + metal::precise::exp(metal::abs(g)));
            float v = (g * (g < 0.0f ? neg : 1.0f - neg)) * u;
            if (RW) {
              v *= rw[m];
            }
            out[size_t(m) * size_t(half_n) + size_t(n)] = static_cast<T>(v);
          } else {
            // (inferd: EPI 1 is never instantiated; MLX's Multiply / Sigmoid ops replaced by plain float math)
            const float g = sc * Cf[i][e];
            const float u = sc * Cf[i][e + kA8Elems];
            out[size_t(m) * size_t(half_n) + size_t(n)] = static_cast<T>(g / (1.0f + metal::exp(-g)) * u);
          }
        }
      }
    }
  } else {
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < TM; ++i) {
      STEEL_PRAGMA_UNROLL
      for (int e = 0; e < kA8Dest; ++e) {
        const int ee = e & 7;
        const int r = ee >> 2;
        const int ms = row_base + i * kA8FragM + int(coord.y) + r * 8;
        if (ms < tile_rows) {
          const int n =
              col_base + (e >> 3) * kA8FragM + int(coord.x) + (ee & 3);
          const int m = row_start + ms;
          const float sc = (ACT ? 1.0f : sa[mt_row[i][r]]) * kWScale;
          out[size_t(m) * size_t(N) + size_t(n)] = static_cast<T>(sc * Cf[i][e]);
        }
      }
    }
  }
}

// ---- inferd glue ----
// Stage A, one scale per row: qa[r, k] = rint(x / s), s = max|x[r]| / 127 (0 -> 1), sa[r] = s. Threadgroup 256 per row.
struct A8StageArgs { int R, K, ldx; };
kernel void ds_a8_stage_row(device const bfloat* x [[buffer(0)]], device int8_t* qa [[buffer(1)]], device float* sa [[buffer(2)]],
                            constant A8StageArgs& p [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  device const bfloat* xr = x + (size_t)r * p.ldx;
  float m = 0.f;
  for (int k = tid; k < p.K; k += 256) m = max(m, abs(float(xr[k])));
  m = simd_max(m);
  threadgroup float part[8];
  if (lane == 0) part[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = 0.f;
  for (int i = 0; i < 8; i++) m = max(m, part[i]);
  const float s = m > 0.f ? m / 127.f : 1.f, inv = 1.f / s;
  device int8_t* qr = qa + (size_t)r * p.K;
  for (int k = tid; k < p.K; k += 256) qr[k] = int8_t(clamp(rint(float(xr[k]) * inv), -127.f, 127.f));
  if (tid == 0) sa[r] = s;
}
// Stage A, one scale per 64-group: sa[g * R + r] (group-major, oMLX's ACT 1 layout). One simdgroup per (group, row).
kernel void ds_a8_stage_g64(device const bfloat* x [[buffer(0)]], device int8_t* qa [[buffer(1)]], device float* sa [[buffer(2)]],
                            constant A8StageArgs& p [[buffer(3)]], uint2 gid [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
  const int g = gid.x, r = gid.y;
  device const bfloat* xr = x + (size_t)r * p.ldx + g * 64;
  const float a = float(xr[lane]), b = float(xr[lane + 32]);
  const float m = simd_max(max(abs(a), abs(b)));
  const float s = m > 0.f ? m / 127.f : 1.f, inv = 1.f / s;
  device int8_t* qr = qa + (size_t)r * p.K + g * 64;
  qr[lane] = int8_t(clamp(rint(a * inv), -127.f, 127.f));
  qr[lane + 32] = int8_t(clamp(rint(b * inv), -127.f, 127.f));
  if (lane == 0) sa[(size_t)g * p.R + r] = s;
}
// Tiles (row_start, expert, rows, 0) of at most BM sorted rows of one expert, from moe_sort's first-row offsets.
struct A8TileArgs { int E, M, BM, max_tiles; };
kernel void ds_a8_tiles(device const int* offs [[buffer(0)]], device uint4* tiles [[buffer(1)]], device uint* count [[buffer(2)]],
                        constant A8TileArgs& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;
  uint n = 0;
  for (int e = 0; e < p.E; e++) {
    const int s = offs[e], end = e + 1 < p.E ? offs[e + 1] : p.M;
    for (int r = s; r < end && (int)n < p.max_tiles; r += p.BM) tiles[n++] = uint4(r, e, min(p.BM, end - r), 0);
  }
  count[0] = n;
}
// rmap[q] = perm[q] / div (sorted row -> token row).
kernel void ds_a8_rmap(device const int* perm [[buffer(0)]], device uint* rmap [[buffer(1)]], constant int2& p [[buffer(2)]],
                       uint q [[thread_position_in_grid]]) {
  if ((int)q < p.x) rmap[q] = uint(perm[q] / p.y);
}

// Entry points. Buffers: 0 qa, 1 sa, 2 w, 3 scales, 4 wu, 5 su, 6 rmap, 7 tiles, 8 tile_count, 9 out, 10 args.
// FMT 1: MXFP4 codes; FMT 2: INT8 codes of an MXFP8 weight (ds_mxfp8_to_int8). Both with E8M0 scales per 32 codes.
struct A8GArgs { int N, K, n_tok; float limit; };
template <int FMT, int WM, int EPI, int SG, int ACT, int SPLIT>
[[kernel]] void ds_a8_mx(device const int8_t* qa [[buffer(0)]], device const float* sa [[buffer(1)]],
                         device const uint32_t* w [[buffer(2)]], device const uchar* scales [[buffer(3)]],
                         device const uint32_t* wu [[buffer(4)]], device const uchar* su [[buffer(5)]],
                         device const uint32_t* rmap [[buffer(6)]], device const uint32_t* tiles [[buffer(7)]],
                         device const uint32_t* tile_count [[buffer(8)]], device bfloat* out [[buffer(9)]],
                         constant A8GArgs& p [[buffer(10)]], uint3 tgp [[threadgroup_position_in_grid]],
                         uint sgid [[simdgroup_index_in_threadgroup]], uint tl [[thread_index_in_threadgroup]]) {
  threadgroup bfloat meta_s[1];
  threadgroup bfloat meta_b[1];
  threadgroup uint meta_e[SG * 16];
  omlx_a8_gather_nax<bfloat, uchar, FMT, FMT == 1 ? 4 : 8, WM, 2, EPI, 1, SG, ACT, SPLIT, 0>(
      qa, sa, (const device short*)sa, w, scales, scales, wu, su, su, sa, sa, sa, rmap, tiles, tile_count[0], p.N, p.K,
      p.n_tok, p.limit, 0.f, 0.f, out, meta_s, meta_b, reinterpret_cast<threadgroup uchar*>(meta_e), tgp, sgid, tl);
}
#define DS_A8_INST(NAME, FMT, WM, EPI, SG, ACT, SPLIT)                                                                     \
  template [[host_name(NAME)]] [[kernel]] void ds_a8_mx<FMT, WM, EPI, SG, ACT, SPLIT>(                                   \
      device const int8_t*, device const float*, device const uint32_t*, device const uchar*, device const uint32_t*,   \
      device const uchar*, device const uint32_t*, device const uint32_t*, device const uint32_t*, device bfloat*,      \
      constant A8GArgs&, uint3, uint, uint);
// routed experts: gate/up (K 5120, paired clamped SwiGLU, separate w1 / w3, BM 64), down (K 2304, group scales, BM 32)
DS_A8_INST("ds_a8_mxfp4_gu", 1, 2, 2, 160, 0, 1)
DS_A8_INST("ds_a8_mxfp4_dn", 1, 1, 0, 72, 1, 0)
// dense MXFP8 projections as one-expert INT8 GEMMs, BM 128, group activation scales, by K / 32
DS_A8_INST("ds_a8_int8_40", 2, 4, 0, 40, 1, 0)
DS_A8_INST("ds_a8_int8_72", 2, 4, 0, 72, 1, 0)
DS_A8_INST("ds_a8_int8_160", 2, 4, 0, 160, 1, 0)
DS_A8_INST("ds_a8_int8_256", 2, 4, 0, 256, 1, 0)

// MXFP8 -> INT8 codes, one thread per 32-code group (oMLX's _MXFP8_TO_INT8_SOURCE, unchanged): E4M3 codes rescaled to
// the group's largest exponent, exact down to three binades below it, round-to-nearest-even below; new E8M0 scale.
kernel void ds_mxfp8_to_int8(device const uint32_t* w [[buffer(0)]], device const uchar* scales [[buffer(1)]],
                             device uint32_t* w8 [[buffer(2)]], device uchar* s8 [[buffer(3)]], constant int& total [[buffer(4)]],
                             uint gid [[thread_position_in_grid]]) {
    if (gid >= uint(total)) {
      return;
    }
    const device uint32_t* src = w + size_t(gid) * 8;
    uint32_t v[8];
    int emax = 1;
    for (int i = 0; i < 8; ++i) {
      v[i] = src[i];
      for (int j = 0; j < 4; ++j) {
        emax = max(emax, int((v[i] >> (8 * j + 3)) & 15u));
      }
    }
    device uint32_t* dst = w8 + size_t(gid) * 8;
    for (int i = 0; i < 8; ++i) {
      uint32_t packed = 0u;
      for (int j = 0; j < 4; ++j) {
        const uint32_t b = (v[i] >> (8 * j)) & 0xffu;
        const int e = int((b >> 3) & 15u);
        const int m = int(b & 7u) | (e ? 8 : 0);
        const int s = max(e, 1) - emax + 3;
        int q;
        if (s >= 0) {
          q = m << s;
        } else {
          const int n = -s;
          const int rem = m & ((1 << n) - 1);
          const int mid = 1 << (n - 1);
          q = m >> n;
          q += (rem > mid || (rem == mid && (q & 1))) ? 1 : 0;
        }
        q = (b & 0x80u) ? -q : q;
        packed |= (uint32_t(q) & 0xffu) << (8 * j);
      }
      dst[i] = packed;
    }
    s8[gid] = uchar(clamp(int(scales[gid]) + emax - 13, 0, 254));
}

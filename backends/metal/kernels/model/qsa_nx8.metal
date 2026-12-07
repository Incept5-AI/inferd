// qsa_nx_kv8 (fn-decode c34, QSA_IX=2 with 8-bit KV): the KV8 sibling of qsa_nx (kernels/model/qsa_nx.metal), kept in
// its own file so qsa_nx.air (bf16 KV) stays byte-for-byte the kernel that was measured. Differences from qsa_nx:
//   * K / V are int8 with one fp32 scale per (kv head, slot) (Ks / Vs, buffers 9 / 10: KV8's layout, kh * ns + slot).
//     The int8 values enter the tensor unit as bf16 (exact: |v| <= 127).
//   * S = (Q k_int^T) x k_scale per key column, after the two halves' scores are added (as qsa_ix's KV8 form).
//   * P V: each probability is multiplied by its key's v_scale x 128 before the fp16 hi + lo split, and O is divided
//     by 128 (a power of two: exact) at the store. The x 128 keeps P x v_scale (v_scale = amax / 127) in the range
//     where the two fp16 pieces carry ~22 bits, as P does in the bf16 kernel. The softmax sum uses the unscaled P.
// Everything below this paragraph is qsa_nx's header and organisation.
//
// qsa_nx (fn-decode c33, QSA_IX=2): tensor-unit QSA prefill attention, one query row per threadgroup,
// K / V read in place through the block table.
//
// Adapted from oMLX 0.8.2's `omlx_qwen4_qsa_nax_query_attention`
// (omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py: _ATTN_SOURCE,
// github.com/jundot/omlx, Copyright 2025 oMLX contributors, Apache License 2.0; licence and the list of changes in
// third_party/omlx/, credited in NOTICE). This file is a modified adaptation (Incept5, 2026), not a verbatim copy.
// What is theirs: the whole organisation of the kernel. One 64-thread threadgroup per (query, kv head); its 12
// grouped heads are rows of one 16-row tensor-unit tile (4 rows idle); two simdgroups split the head dim (each owns
// 128 of the 256 dims of Q K^T and of P V and they add their partial scores through threadgroup memory); the
// threadgroup walks the query's ascending selection 8 groups (32 keys) per step, then its tail; S and O live in
// cooperative tensors; P enters P V as fp16 hi + lo pieces packed along K (|error| <= 2^-24 per probability); O is
// rescaled only when a row max changed; the per-lane head-dim permutation that lets one 16-byte load feed two
// fragments.
// What differs here (inferd's layouts):
//   * queries [T][Hq][D] of the step, the row from a row list (rows[tg.x]); position and sequence from pos / tseq.
//   * K / V are paged head planes ((kh * ns + slot) * D + d): every key row goes through the sequence's block table
//     (a group of 4 tokens never crosses a 32-token block).
//   * the selection is qsa_select's [T][K] (ascending groups), K from the arguments.
//   * output: the partial format of attn_combine (acc[D], max in natural-log units, den) in split 0, and
//     (max = -inf, den = 0) in the other splits, so attn_combine and the gate stay as they are.
// Prefill rows only: the key loop is latency bound (64 sequential steps for 2,048 keys), so a lone decode row is
// slower here than on the tiles or on attn_row1 (laptop mini-FN, one row at 4k: 4.39 -> 5.15 ms per step).
// A row's bits depend only on its own query, selection and keys (not on the step's rows or splits: IDEAS #76).
// This file: 8-bit K / V only (qsa_nx.metal is the bf16 form). grid: threadgroups (rows, Hkv), 64 threads.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

struct GqaArgs { int T, Hq, Hkv, Dh, max_blocks, splits, chunk, proj_stride; float scale; int qtiles, own_splits, ns, win, gated; };
struct QsaIxArgs { int K, ratio, dense_end; };

// 8 int8 values (8-byte aligned: the offsets below are multiples of 8 elements) widened to bf16 exactly.
static inline vec<bfloat, 8> ld8(const device char* p) {
  const vec<char, 8> c = *(const device vec<char, 8>*)p;
  vec<bfloat, 8> r;
  UNROLL for (short i = 0; i < 8; ++i) {
    r[i] = bfloat(float(c[i]));
  }
  return r;
}

// Built twice (build.sh): as is, the GQ 12 kernel `qsa_nx_kv8` (Flash-Next); with -DQSA_NX_GQA=8 -DQSA_NX_NAME=qsa_nx_kv8_g8,
// the GQ 8 kernel (Qwen4-35B-A3B: 8 heads in rows 0..7 of the 16-row tile, rows 8..15 idle).
#ifndef QSA_NX_GQA
#define QSA_NX_GQA 12
#define QSA_NX_NAME qsa_nx_kv8
#endif
[[kernel, max_total_threads_per_threadgroup(64)]] void QSA_NX_NAME(
    device const bfloat* q [[buffer(0)]], device const char* Kc [[buffer(1)]], device const char* Vc [[buffer(2)]],
    device const int* block_table [[buffer(3)]], device const int* pos [[buffer(4)]],
    device const int* tseq [[buffer(5)]], device float* part [[buffer(6)]], constant GqaArgs& p [[buffer(7)]],
    device const int* rows [[buffer(8)]], device const float* Ks [[buffer(9)]], device const float* Vs [[buffer(10)]],
    device const int* sel [[buffer(11)]], constant QsaIxArgs& qa [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]], ushort dh [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  // Tensor-unit fragments (MLX NAX layout): each lane holds rows (fm, fm + 8) x columns (fn .. fn + 3) of a 16x16
  // fragment. Rows are the GQA (12 or 8) heads of the query (rows GQA..15 idle); columns of S are keys.
  constexpr int D = 256, GQA = QSA_NX_GQA;
  constexpr int TDH = 8;  // 16-wide head-dim fragments per half
  constexpr int SB = 8;   // groups (4 tokens each) per step: 32 keys
  typedef half PT;
  constexpr int PV_TERMS = 2, PV_K = 32;
  threadgroup float xchg[2][8 * 32];

  const int t = rows[tg.x], kvh = int(tg.y);
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * 4;

  const float scale2 = p.scale * 1.44269504089f;
  const int L = pos[t] + 1;                      // keys [0, L) are visible
  const int complete = L >> 2;
  const int nsel = min(qa.K, complete);
  const int ntail = L - (complete << 2);         // 0..3 tail tokens
  const int U = nsel + (ntail > 0 ? 1 : 0);      // groups: selection, then tail
  const int nsteps = (U + SB - 1) / SB;
  const bool r1_ok = fm + 8 < GQA;               // row fm + 8 is a real head
  const int h0 = kvh * GQA + fm;
  const int h1 = kvh * GQA + (r1_ok ? fm + 8 : fm);

  // Head dims are permuted per lane: fragment pair (2j, 2j + 1) covers the 8 contiguous dims 32 j + 2 fn .. + 7 (the
  // first four in fragment 2j) of Q/K and of V/O, so one 16-byte load feeds both fragments.
  const short fcol = 2 * fn;
  const device char* kb = Kc + (size_t)kvh * p.ns * D + dh * 128 + fcol;
  const device char* vb = Vc + (size_t)kvh * p.ns * D + dh * 128 + fcol;
  const device float* ksb = Ks + (size_t)kvh * p.ns;
  const device float* vsb = Vs + (size_t)kvh * p.ns;
  const device bfloat* qp0 = q + ((size_t)t * p.Hq + h0) * D + dh * 128 + fcol;
  const device bfloat* qp1 = q + ((size_t)t * p.Hq + h1) * D + dh * 128 + fcol;
  const device int* blk = sel + (size_t)t * qa.K;
  const device int* bt = block_table + (size_t)tseq[t] * p.max_blocks;

  constexpr auto qk_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, 32, false, true, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<qk_desc, metal::execution_simdgroup> qk_op;
  constexpr auto pv_desc = mpp::tensor_ops::matmul2d_descriptor(
      16, 32, PV_K, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<pv_desc, metal::execution_simdgroup> pv_op;
  auto qa_ct = qk_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto kb_ct = qk_op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  using qa_t = metal::remove_addrspace_t<decltype(qa_ct)>;
  using kb_t = metal::remove_addrspace_t<decltype(kb_ct)>;
  auto pa_ct = pv_op.template get_left_input_cooperative_tensor<PT, bfloat, float>();
  auto vb_ct = pv_op.template get_right_input_cooperative_tensor<PT, bfloat, float>();
  using pa_t = metal::remove_addrspace_t<decltype(pa_ct)>;
  using vb_t = metal::remove_addrspace_t<decltype(vb_ct)>;
  // O over this half of D: of<j> holds dim fragments (2 j, 2 j + 1).
  auto of0 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
  auto of1 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
  auto of2 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
  auto of3 = pv_op.template get_destination_cooperative_tensor<pa_t, vb_t, float>();
  UNROLL for (short i = 0; i < 16; ++i) {
    of0[i] = 0.0f;
    of1[i] = 0.0f;
    of2[i] = 0.0f;
    of3[i] = 0.0f;
  }
  float max_s[2] = {-FLT_MAX, -FLT_MAX};
  float sum_s[2] = {0.0f, 0.0f};

  // Step metadata, prefetched one step ahead: the group of each key row this lane loads (keys 16 (r / 2) + fm +
  // 8 (r % 2) -> slot key / 4) and the number of visible tokens of this lane's S column group (slot 4 f + fn / 4).
  auto blk_at = [&](int u) -> int { return u < nsel ? blk[u] : complete; };
  int nrow_b[4];
  int ncol_n[2];
  int ncol_b[2];  // the group of this lane's S column group (scales of its four tokens)
  auto fetch = [&](int u0) {
    UNROLL for (short r = 0; r < 4; ++r) {
      const int u = u0 + ((16 * (r >> 1) + fm + 8 * (r & 1)) >> 2);
      nrow_b[r] = u < U ? blk_at(u) : 0;
    }
    UNROLL for (short f = 0; f < 2; ++f) {
      const int u = u0 + 4 * f + (fn >> 2);
      ncol_n[f] = u < nsel ? 4 : (u < U ? ntail : 0);
      ncol_b[f] = u < U ? blk_at(u) : 0;
    }
  };
  fetch(0);

  for (int step = 0; step < nsteps; ++step) {
    // Keys of the tail group past the row are masked, but P = 0 must never meet unwritten V (0 * NaN = NaN): they
    // re-read the row's last key instead. Then the paged slot of the position.
    uint krow[4];
    UNROLL for (short r = 0; r < 4; ++r) {
      const int tp = min(nrow_b[r] * 4 + (fm & 3), L - 1);
      krow[r] = uint(bt[tp >> 5] * 32 + (tp & 31));
    }
    int nvis[2];
    float ksc[2][4], vsc[2][4];  // scales of this lane's S columns (fn .. fn + 3 of fragment f), masked keys clamped
    UNROLL for (short f = 0; f < 2; ++f) {
      nvis[f] = ncol_n[f];
      UNROLL for (short j = 0; j < 4; ++j) {
        const int tp = min(ncol_b[f] * 4 + j, L - 1);
        const int slot = bt[tp >> 5] * 32 + (tp & 31);
        ksc[f][j] = ksb[slot];
        vsc[f][j] = vsb[slot] * 128.0f;
      }
    }
    if (step + 1 < nsteps) {
      fetch((step + 1) * SB);
    }

    // S = Q K^T over this half of D: one 16x32x32 op per 32 head dims.
    auto s_ct = qk_op.template get_destination_cooperative_tensor<qa_t, kb_t, float>();
    UNROLL for (short i = 0; i < 16; ++i) {
      s_ct[i] = 0.0f;
    }
    UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
      const vec<bfloat, 8> qa8 = *(const device vec<bfloat, 8>*)(qp0 + 32 * jj);
      const vec<bfloat, 8> qb8 = r1_ok ? *(const device vec<bfloat, 8>*)(qp1 + 32 * jj) : vec<bfloat, 8>(0);
      const vec<bfloat, 8> a0 = ld8(kb + ((size_t)krow[0] * D + 32 * jj));
      const vec<bfloat, 8> a1 = ld8(kb + ((size_t)krow[1] * D + 32 * jj));
      const vec<bfloat, 8> a2 = ld8(kb + ((size_t)krow[2] * D + 32 * jj));
      const vec<bfloat, 8> a3 = ld8(kb + ((size_t)krow[3] * D + 32 * jj));
      UNROLL for (short j = 0; j < 4; ++j) {
        qa_ct[j] = qa8[j];
        qa_ct[4 + j] = qb8[j];
        qa_ct[8 + j] = qa8[4 + j];
        qa_ct[12 + j] = qb8[4 + j];
        kb_ct[j] = a0[j];
        kb_ct[4 + j] = a1[j];
        kb_ct[8 + j] = a2[j];
        kb_ct[12 + j] = a3[j];
        kb_ct[16 + j] = a0[4 + j];
        kb_ct[20 + j] = a1[4 + j];
        kb_ct[24 + j] = a2[4 + j];
        kb_ct[28 + j] = a3[4 + j];
      }
      qk_op.run(qa_ct, kb_ct, s_ct);
    }
    vec<float, 8> s[2];
    UNROLL for (short i = 0; i < 8; ++i) {
      s[0][i] = s_ct[i];
      s[1][i] = s_ct[8 + i];
    }

    // Add the other half's partial scores, one 16-key fragment at a time.
    UNROLL for (short f = 0; f < 2; ++f) {
      threadgroup float* mine = xchg[dh];
      const threadgroup float* peer = xchg[1 - dh];
      UNROLL for (short i = 0; i < 8; ++i) {
        mine[lane * 8 + i] = s[f][i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      UNROLL for (short i = 0; i < 8; ++i) {
        s[f][i] += peer[lane * 8 + i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Scale and mask: this lane's columns fn..fn+3 of fragment f are the four tokens of one group; the first nvis
    // of them are visible. KV8: the key's scale first (S = (q . k_int) x k_scale), then the softmax scale.
    UNROLL for (short f = 0; f < 2; ++f) {
      UNROLL for (short j = 0; j < 4; ++j) {
        const bool ok = j < nvis[f];
        s[f][j] = ok ? (s[f][j] * ksc[f][j]) * scale2 : -INFINITY;
        s[f][4 + j] = ok ? (s[f][4 + j] * ksc[f][j]) * scale2 : -INFINITY;
      }
    }
    // Online softmax per row (rows fm and fm + 8 of the fragments), in log2 units.
    float factor[2];
    UNROLL for (short i = 0; i < 2; ++i) {
      float m = -INFINITY;
      UNROLL for (short f = 0; f < 2; ++f) {
        m = max(m, max(max(s[f][4 * i], s[f][4 * i + 1]), max(s[f][4 * i + 2], s[f][4 * i + 3])));
      }
      m = max(m, simd_shuffle_xor(m, ushort(1)));
      m = max(m, simd_shuffle_xor(m, ushort(8)));
      const float new_max = max(max_s[i], m);
      float rs = 0.0f;
      UNROLL for (short f = 0; f < 2; ++f) {
        UNROLL for (short j = 0; j < 4; ++j) {
          s[f][4 * i + j] = fast::exp2(s[f][4 * i + j] - new_max);
          rs += s[f][4 * i + j];
        }
      }
      rs += simd_shuffle_xor(rs, ushort(1));
      rs += simd_shuffle_xor(rs, ushort(8));
      factor[i] = fast::exp2(max_s[i] - new_max);
      max_s[i] = new_max;
      sum_s[i] = sum_s[i] * factor[i] + rs;
    }
    // O *= factor (exact no-op when every factor of the simdgroup is 1).
    if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
      UNROLL for (short h = 0; h < 2; ++h) {
        UNROLL for (short j = 0; j < 4; ++j) {
          of0[8 * h + j] *= factor[0];
          of0[8 * h + 4 + j] *= factor[1];
          of1[8 * h + j] *= factor[0];
          of1[8 * h + 4 + j] *= factor[1];
          of2[8 * h + j] *= factor[0];
          of2[8 * h + 4 + j] *= factor[1];
          of3[8 * h + j] *= factor[0];
          of3[8 * h + 4 + j] *= factor[1];
        }
      }
    }
    // O += P V over this half of D (V fragments are [16 keys x 16 dims]). The tensor unit takes P as two fp16 pieces
    // whose sum is P, packed along K into one 16x32x32 op.
    UNROLL for (short f = 0; f < 2; ++f) {
      vec<PT, 8> pc[PV_TERMS];
      {
        vec<float, 8> rest = s[f];
        UNROLL for (short j = 0; j < 4; ++j) {  // P x v_scale x 128 (the softmax sum above used P)
          rest[j] *= vsc[f][j];
          rest[4 + j] *= vsc[f][j];
        }
        UNROLL for (short tt = 0; tt < PV_TERMS; ++tt) {
          UNROLL for (short i = 0; i < 8; ++i) {
            const PT piece = PT(rest[i]);
            pc[tt][i] = piece;
            rest[i] -= float(piece);
          }
        }
      }
      UNROLL for (short id = 0; id < TDH; id += 2) {
        const vec<bfloat, 8> ra = ld8(vb + ((size_t)krow[2 * f] * D + 16 * id));
        const vec<bfloat, 8> rb = ld8(vb + ((size_t)krow[2 * f + 1] * D + 16 * id));
        UNROLL for (short j = 0; j < 4; ++j) {
          vb_ct[j] = ra[j];
          vb_ct[4 + j] = rb[j];
          vb_ct[8 + j] = ra[4 + j];
          vb_ct[12 + j] = rb[4 + j];
          vb_ct[16 + j] = ra[j];
          vb_ct[20 + j] = rb[j];
          vb_ct[24 + j] = ra[4 + j];
          vb_ct[28 + j] = rb[4 + j];
        }
        UNROLL for (short i = 0; i < 8; ++i) {
          pa_ct[i] = pc[0][i];
          pa_ct[8 + i] = pc[1][i];
        }
        if (id == 0) {
          pv_op.run(pa_ct, vb_ct, of0);
        } else if (id == 2) {
          pv_op.run(pa_ct, vb_ct, of1);
        } else if (id == 4) {
          pv_op.run(pa_ct, vb_ct, of2);
        } else {
          pv_op.run(pa_ct, vb_ct, of3);
        }
      }
    }
  }

  const int stride = D + 2;
  UNROLL for (short i = 0; i < 2; ++i) {
    if (i == 1 && !r1_ok) {
      continue;
    }
    const int h = i == 0 ? h0 : h1;
    const int d0 = dh * 128 + fcol;
    device float* po = part + (((size_t)t * p.Hq + h) * p.splits) * stride;
    UNROLL for (short jj = 0; jj < TDH / 2; ++jj) {
      UNROLL for (short j = 0; j < 4; ++j) {
        float e0, e1;
        if (jj == 0) {
          e0 = of0[4 * i + j];
          e1 = of0[8 + 4 * i + j];
        } else if (jj == 1) {
          e0 = of1[4 * i + j];
          e1 = of1[8 + 4 * i + j];
        } else if (jj == 2) {
          e0 = of2[4 * i + j];
          e1 = of2[8 + 4 * i + j];
        } else {
          e0 = of3[4 * i + j];
          e1 = of3[8 + 4 * i + j];
        }
        const int da = d0 + 32 * jj + j, db = da + 4;
        po[da] = e0 * 0.0078125f;  // / 128 (exact)
        po[db] = e1 * 0.0078125f;
      }
    }
    if (dh == 0 && fn == 0) {  // one lane per row: (max, den), and the other splits empty
      po[D] = max_s[i] * 0.69314718056f;
      po[D + 1] = sum_s[i];
      for (int z = 1; z < p.splits; z++) {
        po[z * stride + D] = -INFINITY;
        po[z * stride + D + 1] = 0.f;
      }
    }
  }
}


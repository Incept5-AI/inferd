// MLX's FP-quantized kernels (mxfp8 / mxfp4, group 32), non-NAX: qmv_fast, gather_qmv_fast, qmm_t, gather_qmm_rhs.
// Vendored from ml-explore/mlx v0.32.3 (mlx/backend/metal/kernels, MIT, third_party/mlx/LICENSE) for DeepSeek-V4.1's
// oMLX checkpoints; only the bfloat instantiations of the two MX modes are kept.

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/quantized_utils.h"
#include "mlx/backend/metal/kernels/fp_quantized.h"

#define instantiate_quantized(mode, name, type, group_size, bits) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits, \
      fp_ ## name,    \
      type,           \
      group_size,     \
      bits)           \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_hgs", \
      fp_ ## name,    \
      type,           \
      group_size,     \
      bits,           \
      true)

#define instantiate_quantized_batched(mode, name, type, batched, group_size, bits) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_batch_" #batched, \
      fp_ ## name,    \
      type,           \
      group_size,     \
      bits,           \
      batched)        \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_batch_" #batched "_hgs", \
      fp_ ## name,    \
      type,           \
      group_size,     \
      bits,           \
      batched,        \
      true)

#define instantiate_quantized_aligned(mode, name, type, aligned, group_size, bits) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_alN_" #aligned, \
      fp_ ## name,    \
      type,    \
      group_size,      \
      bits,       \
      aligned)

#define instantiate_quantized_aligned_hgs(mode, name, type, aligned, group_size, bits) \
  instantiate_quantized_aligned(mode, name, type, aligned, group_size, bits) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_alN_" #aligned "_hgs", \
      fp_ ## name,    \
      type,    \
      group_size,      \
      bits,       \
      aligned,    \
      true)

#define instantiate_quantized_aligned_batched(mode, name, type, aligned, batched, group_size, bits) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_alN_" #aligned "_batch_" #batched, \
      fp_ ## name,    \
      type,    \
      group_size,      \
      bits,       \
      aligned, \
      batched)

#define instantiate_quantized_aligned_batched_hgs(mode, name, type, aligned, batched, group_size, bits) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_alN_" #aligned "_batch_" #batched "_hgs", \
      fp_ ## name,    \
      type,    \
      group_size,      \
      bits,       \
      aligned, \
      batched, \
      true)

#define instantiate_quantized_qmv_fast(mode, type, results, batched, group_size, bits) \
  instantiate_kernel( \
      #mode "_qmv_fast_" #type "_gs_" #group_size "_b_" #bits "_r_" #results "_batch_" #batched, \
      fp_qmv_fast, \
      type, \
      group_size, \
      bits, \
      batched, \
      false, \
      results) \
  instantiate_kernel( \
      #mode "_qmv_fast_" #type "_gs_" #group_size "_b_" #bits "_r_" #results "_batch_" #batched "_hgs", \
      fp_qmv_fast, \
      type, \
      group_size, \
      bits, \
      batched, \
      true, \
      results)

#define instantiate_quantized_qmv_fast_r2(mode, type, group_size, bits) \
  instantiate_quantized_qmv_fast(mode, type, 2, 1, group_size, bits) \
  instantiate_quantized_qmv_fast(mode, type, 2, 0, group_size, bits)

#define instantiate_quantized_quad(mode, name, type, D, batched, group_size, bits) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_d_" #D "_batch_" #batched, \
      fp_ ## name,    \
      type,    \
      group_size,      \
      bits,       \
      D,       \
      batched)

#define instantiate_quantized_wide(mode, name, type, vecs_per_tg, k_lanes, group_size, bits, batched) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_nv_" #vecs_per_tg "_kl_" #k_lanes "_batch_" #batched, \
      fp_ ## name,    \
      type,    \
      group_size,      \
      bits,       \
      vecs_per_tg,       \
      k_lanes,       \
      batched)

#define instantiate_quantized_split_k(mode, name, type, split_k, group_size, bits) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_spk_" #split_k, \
      fp_ ## name,    \
      type,    \
      group_size,      \
      bits,       \
      split_k)

#define instantiate_gather_qmm_rhs(func, name, type, bm, bn, bk, wm, wn, transpose, mode, group_size, bits) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_bm_" #bm "_bn_" #bn "_bk_" #bk "_wm_" #wm "_wn_" #wn, \
      func,    \
      type,    \
      group_size,      \
      bits,       \
      bm,      \
      bn,      \
      bk,      \
      wm,      \
      wn,      \
      transpose) \
  instantiate_kernel( \
      #mode "_" #name "_" #type "_gs_" #group_size "_b_" #bits "_bm_" #bm "_bn_" #bn "_bk_" #bk "_wm_" #wm "_wn_" #wn "_hgs", \
      func,    \
      type,    \
      group_size,      \
      bits,       \
      bm,      \
      bn,      \
      bk,      \
      wm,      \
      wn,      \
      transpose, \
      true)

#define instantiate_quantized_batched_wrap(name, type, mode, group_size, bits) \
  instantiate_quantized_batched(mode, name, type, 1, group_size, bits)         \
  instantiate_quantized_batched(mode, name, type, 0, group_size, bits)

#define instantiate_quantized_all_batched(type, mode, group_size, bits) \
  instantiate_quantized_batched_wrap(qmv_fast, type, mode, group_size, bits) \
  instantiate_quantized_batched_wrap(qmv, type, mode, group_size, bits)      \
  instantiate_quantized_batched_wrap(qvm, type, mode, group_size, bits) \
  instantiate_quantized_batched_wrap(qmm_n, type, mode, group_size, bits)

#define instantiate_quantized_all_single(type, mode, group_size, bits) \
  instantiate_quantized(mode, gather_qmv_fast, type, group_size, bits) \
  instantiate_quantized(mode, gather_qmv, type, group_size, bits)      \
  instantiate_quantized(mode, gather_qvm, type, group_size, bits) \
  instantiate_quantized(mode, gather_qmm_n, type, group_size, bits)

#define instantiate_quantized_all_aligned(type, mode, group_size, bits) \
  instantiate_quantized_aligned_hgs(mode, gather_qmm_t, type, true, group_size, bits)  \
  instantiate_quantized_aligned_hgs(mode, gather_qmm_t, type, false, group_size, bits) \
  instantiate_quantized_aligned_batched(mode, qmm_t, type, true, 1, group_size, bits)  \
  instantiate_quantized_aligned_batched(mode, qmm_t, type, true, 0, group_size, bits)  \
  instantiate_quantized_aligned_batched(mode, qmm_t, type, false, 1, group_size, bits) \
  instantiate_quantized_aligned_batched(mode, qmm_t, type, false, 0, group_size, bits)

#define instantiate_quantized_qmm_hgs(type) \
  instantiate_quantized_aligned_batched_hgs(nvfp4, qmm_t, type, true, 0, 16, 4)  \
  instantiate_quantized_aligned_batched_hgs(nvfp4, qmm_t, type, false, 0, 16, 4)

#define instantiate_quantized_all_quad(type, mode, group_size, bits) \
  instantiate_quantized_quad(mode, qmv_quad, type, 64, 1, group_size, bits)  \
  instantiate_quantized_quad(mode, qmv_quad, type, 64, 0, group_size, bits)  \
  instantiate_quantized_quad(mode, qmv_quad, type, 128, 1, group_size, bits) \
  instantiate_quantized_quad(mode, qmv_quad, type, 128, 0, group_size, bits)

// vecs_per_tg (input-vector tile) 2..5; the fp path uses k_lanes=16.
#define instantiate_quantized_wide_wrap(mode, name, type, vecs_per_tg, k_lanes, group_size, bits) \
  instantiate_quantized_wide(mode, name, type, vecs_per_tg, k_lanes, group_size, bits, 0)         \
  instantiate_quantized_wide(mode, name, type, vecs_per_tg, k_lanes, group_size, bits, 1)

#define instantiate_quantized_all_wide(type, mode, group_size, bits) \
  instantiate_quantized_wide_wrap(mode, qmv_wide, type, 2, 16, group_size, bits) \
  instantiate_quantized_wide_wrap(mode, qmv_wide, type, 3, 16, group_size, bits) \
  instantiate_quantized_wide_wrap(mode, qmv_wide, type, 4, 16, group_size, bits) \
  instantiate_quantized_wide_wrap(mode, qmv_wide, type, 5, 16, group_size, bits)

#define instantiate_quantized_all_splitk(type, mode, group_size, bits) \
  instantiate_quantized_split_k(mode, qvm_split_k, type, 8, group_size, bits) \
  instantiate_quantized_split_k(mode, qvm_split_k, type, 32, group_size, bits) \
  instantiate_quantized_aligned(mode, qmm_t_splitk, type, true, group_size, bits) \
  instantiate_quantized_aligned(mode, qmm_t_splitk, type, false, group_size, bits)

#define instantiate_quantized_all_rhs(type, mode, group_size, bits) \
  instantiate_gather_qmm_rhs(fp_gather_qmm_rhs, gather_qmm_rhs_nt, type, 16, 32, 32, 1, 2, true, mode, group_size, bits) \
  instantiate_gather_qmm_rhs(fp_gather_qmm_rhs, gather_qmm_rhs_nn, type, 16, 32, 32, 1, 2, false, mode, group_size, bits)

#define instantiate_quantize_dequantize(type, mode, group_size, bits, has_global_scale) \
  instantiate_kernel(       \
    #mode "_quantize_dequantize_" #type "_gs_" #group_size "_b_" #bits "_hgs_" #has_global_scale, \
    fp_quantize_dequantize, \
    type,                   \
    group_size,             \
    bits,                   \
    has_global_scale)       \
  instantiate_kernel(       \
    #mode "_quantize_" #type "_gs_" #group_size "_b_" #bits "_hgs_" #has_global_scale, \
    fp_quantize,            \
    type,                   \
    group_size,             \
    bits,                   \
    has_global_scale)       \
  instantiate_kernel(       \
    #mode "_dequantize_" #type "_gs_" #group_size "_b_" #bits "_hgs_" #has_global_scale, \
    fp_dequantize,          \
    type,                   \
    group_size,             \
    bits,                   \
    has_global_scale)

#define instantiate_quantized_modes(type, mode, group_size, bits) \
  instantiate_quantized_all_batched(type, mode, group_size, bits) \
  instantiate_quantized_all_single(type, mode, group_size, bits)  \
  instantiate_quantized_all_quad(type, mode, group_size, bits)    \
  instantiate_quantized_all_wide(type, mode, group_size, bits)    \
  instantiate_quantized_all_splitk(type, mode, group_size, bits)  \
  instantiate_quantized_all_aligned(type, mode, group_size, bits) \
  instantiate_quantized_all_rhs(type, mode, group_size, bits)

#define instantiate_quantized_types(type) \
  instantiate_quantized_modes(type, mxfp8, 32, 8) \
  instantiate_quantized_modes(type, mxfp4, 32, 4)

instantiate_quantized_types(bfloat16_t)
// NVFP4 (group 16, E4M3 scales, per-matrix f32 global scale) gathered GEMVs: Inkling 2 Mini's experts (22 Nov 2026).
instantiate_quantized(nvfp4, gather_qmv, bfloat16_t, 16, 4)
instantiate_quantized(nvfp4, gather_qmv_fast, bfloat16_t, 16, 4)
// clang-format on

// ---- p20-ds (22 Nov): expert GEMV with each expert's weights read once for all the (row, pick) pairs that chose it
// (DeepSeek DSpark verify rows and B > 1 decode). Per pair, the arithmetic is fp_qmv_fast_impl's (FAST) or
// fp_qmv_impl's main path (K not a multiple of the 512 block: the tail through qdot_safe) line for line, in the same
// order, so each pair's output has the bits of mxfp4_gather_qmv[_fast] on that pair alone (tools/ds_xqmv_test).
// ds_xplan (one thread) groups the pairs by expert in first-appearance order, at most XMR pairs a group:
//   plan[0] = groups; plan[1 + 2g] = expert, plan[2 + 2g] = count; plan[1 + 2 * maxg + XMR * g + j] = pair index.
// ds_xqmv: grid (maxg, N / 8), 64 threads (2 simdgroups x 4 outputs, as qmv). Pair p reads x row p / xdiv and writes
// y row p. Groups past plan[0] exit.
constant constexpr int XMR = 8;
struct DsXArgs { int K, N, xdiv, maxg; long wstr, sstr; };
kernel void ds_xplan(device const int* ridx [[buffer(0)]], device int* plan [[buffer(1)]], constant int& np [[buffer(2)]],
                     constant int& maxg [[buffer(3)]], constant int& cap [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;
  int ng = 0;
  for (int p = 0; p < np; p++) {
    const int e = ridx[p];
    int g = -1;
    for (int q = 0; q < ng; q++) if (plan[1 + 2 * q] == e && plan[2 + 2 * q] < cap) { g = q; break; }
    if (g < 0) { g = ng++; plan[1 + 2 * g] = e; plan[2 + 2 * g] = 0; }
    plan[1 + 2 * maxg + XMR * g + plan[2 + 2 * g]] = p;
    plan[2 + 2 * g] += 1;
  }
  plan[0] = ng;
}
// ds_xplan_par (ds-mac, 15 Dec): the same plan built by one threadgroup in parallel (ds_xplan is one thread: 2.1 ms at
// 384 pairs, 40 times a step). Groups are in expert order (ds_xplan: first appearance); within a group the pairs keep
// increasing pair order; a group holds at most cap pairs. Each pair's arithmetic does not depend on its group, so the
// outputs are bit-identical (tools/ds_xqmv_test). Expert ids < 512; launch with 1024 threads.
kernel void ds_xplan_par(device const int* ridx [[buffer(0)]], device int* plan [[buffer(1)]], constant int& np [[buffer(2)]],
                         constant int& maxg [[buffer(3)]], constant int& cap [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]]) {
  threadgroup int cnt[512];
  threadgroup int gb[512];
  threadgroup int rx[1024];
  for (uint e = t; e < 512; e += nt) cnt[e] = 0;
  for (uint p = t; p < (uint)np && p < 1024; p += nt) rx[p] = ridx[p];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = t; e < 512; e += nt) {
    int c = 0;
    for (int p = 0; p < np; p++) c += rx[p] == (int)e;
    cnt[e] = c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t == 0) {
    int g = 0;
    for (int e = 0; e < 512; e++) { gb[e] = g; g += (cnt[e] + cap - 1) / cap; }
    plan[0] = g;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = t; e < 512; e += nt)
    for (int c = 0; c * cap < cnt[e]; c++) {
      const int g = gb[e] + c;
      plan[1 + 2 * g] = (int)e;
      plan[2 + 2 * g] = min(cap, cnt[e] - c * cap);
    }
  for (uint p = t; p < (uint)np; p += nt) {
    const int e = rx[p];
    int slot = 0;
    for (uint q = 0; q < p; q++) slot += rx[q] == e;
    plan[1 + 2 * maxg + XMR * (gb[e] + slot / cap) + slot % cap] = (int)p;
  }
}
// DUAL: two matrices of the same shape on the same x (gate and up) in one launch: grid y covers N / 8 of each; the second
// half reads w2 / s2 and writes y2. Same per-output arithmetic.
// MR (p20-ds verify row cost, IDEAS #59): the most pairs a group holds (ds_xplan's cap); accumulators sized for it.
// SW (ds-mac, 15 Dec): grid (output blocks, groups) instead of (groups, output blocks), so neighbouring threadgroups
// stream one expert's rows (the gather GEMV's order) rather than one row block of every expert. Launch shape only.
template <typename T, int group_size, int bits, bool FAST, bool DUAL = false, int MR = XMR, bool SW = false>
[[kernel]] void ds_xqmv(const device uint32_t* w_ [[buffer(0)]], const device uint8_t* scales_ [[buffer(1)]],
                        const device T* x [[buffer(2)]], const device int* plan [[buffer(3)]], device T* y_ [[buffer(4)]],
                        constant DsXArgs& a [[buffer(5)]], const device uint32_t* w2 [[buffer(6)]],
                        const device uint8_t* s2 [[buffer(7)]], device T* y2 [[buffer(8)]],
                        uint3 tid_in [[threadgroup_position_in_grid]],
                        uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]]) {
  const int ny = (a.N + 7) / 8;
  const uint3 tid_ = SW ? uint3(tid_in.y, tid_in.x, tid_in.z) : tid_in;
  const bool second = DUAL && (int)tid_.y >= ny;
  const device uint32_t* w = second ? w2 : w_;
  const device uint8_t* scales = second ? s2 : scales_;
  device T* y = second ? y2 : y_;
  const uint3 tid = uint3(tid_.x, second ? tid_.y - ny : tid_.y, tid_.z);
  const int gi = tid.x;
  if (gi >= plan[0]) return;
  const int ex = plan[1 + 2 * gi], n = plan[2 + 2 * gi];
  const device int* pairs = plan + 1 + 2 * a.maxg + XMR * gi;
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int packs_per_thread = FAST ? 2 : 1;
  constexpr int pack_factor = get_pack_factor<32, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack<32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;
  typedef float U;
  const int in_vec_size = a.K, out_vec_size = a.N;
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / group_size;
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) + simd_gid * results_per_simdgroup;
  if (out_row >= out_vec_size) return;
  const device uint8_t* ws = (const device uint8_t*)(w + ex * a.wstr) + out_row * in_vec_size_w +
                             simd_lid * packs_per_thread * bytes_per_pack;
  const device uint8_t* sc = scales + ex * a.sstr + out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  thread U x_thread[values_per_thread];
  thread U result[MR][results_per_simdgroup];
  for (int j = 0; j < MR; j++)
    for (int r = 0; r < results_per_simdgroup; r++) result[j][r] = 0;
  int k = 0;
  for (; FAST ? k < in_vec_size : k < in_vec_size - block_size; k += block_size) {
    for (int j = 0; j < MR; j++) {
      if (j >= n) break;
      const device T* xp = x + (size_t)(pairs[j] / a.xdiv) * in_vec_size + k + simd_lid * values_per_thread;
      load_vector<T, U, values_per_thread>(xp, x_thread);
      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device auto* sl = sc + row * in_vec_size_g;
        U s = dequantize_scale<U, group_size>(sl[0]);
        result[j][row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
      }
    }
    ws += block_size * bytes_per_pack / pack_factor;
    sc += block_size / group_size;
  }
  if (!FAST) {
    const int remaining = clamp(static_cast<int>(in_vec_size - k - simd_lid * values_per_thread), 0, values_per_thread);
    if (remaining > 0)
      for (int j = 0; j < MR; j++) {
        if (j >= n) break;
        const device T* xp = x + (size_t)(pairs[j] / a.xdiv) * in_vec_size + k + simd_lid * values_per_thread;
        load_vector_safe<T, U, values_per_thread>(xp, x_thread, remaining);
        for (int row = 0; row < results_per_simdgroup; row++) {
          auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
          const device auto* sl = sc + row * in_vec_size_g;
          U s = dequantize_scale<U, group_size>(sl[0]);
          result[j][row] += qdot_safe<U, values_per_thread, bits>(wl, x_thread, s, remaining);
        }
      }
  }
  for (int j = 0; j < MR; j++) {
    if (j >= n) break;
    device T* yp = y + (size_t)pairs[j] * out_vec_size + out_row;
    for (int row = 0; row < results_per_simdgroup; row++) {
      const U r = simd_sum(result[j][row]);
      if (simd_lid == 0) yp[row] = static_cast<T>(r);
    }
  }
}
#define DS_XQMV_INST(name, fast, dual) \
  template [[host_name(name)]] [[kernel]] void ds_xqmv<bfloat16_t, 32, 4, fast, dual>( \
      const device uint32_t*, const device uint8_t*, const device bfloat16_t*, const device int*, device bfloat16_t*, \
      constant DsXArgs&, const device uint32_t*, const device uint8_t*, device bfloat16_t*, uint3, uint, uint);
DS_XQMV_INST("ds_xqmv_fast_mxfp4", true, false)
DS_XQMV_INST("ds_xqmv_mxfp4", false, false)
DS_XQMV_INST("ds_xqmv2_fast_mxfp4", true, true)
DS_XQMV_INST("ds_xqmv2_mxfp4", false, true)
#define DS_XQMV_INSTM(name, fast, dual, mr) \
  template [[host_name(name)]] [[kernel]] void ds_xqmv<bfloat16_t, 32, 4, fast, dual, mr>( \
      const device uint32_t*, const device uint8_t*, const device bfloat16_t*, const device int*, device bfloat16_t*, \
      constant DsXArgs&, const device uint32_t*, const device uint8_t*, device bfloat16_t*, uint3, uint, uint);
DS_XQMV_INSTM("ds_xqmv_fast_mxfp4_m2", true, false, 2) DS_XQMV_INSTM("ds_xqmv_mxfp4_m2", false, false, 2)
DS_XQMV_INSTM("ds_xqmv2_fast_mxfp4_m2", true, true, 2) DS_XQMV_INSTM("ds_xqmv2_mxfp4_m2", false, true, 2)
DS_XQMV_INSTM("ds_xqmv_fast_mxfp4_m4", true, false, 4) DS_XQMV_INSTM("ds_xqmv_mxfp4_m4", false, false, 4)
DS_XQMV_INSTM("ds_xqmv2_fast_mxfp4_m4", true, true, 4) DS_XQMV_INSTM("ds_xqmv2_mxfp4_m4", false, true, 4)
#define DS_XQMV_INSTS(name, fast, dual, mr) \
  template [[host_name(name)]] [[kernel]] void ds_xqmv<bfloat16_t, 32, 4, fast, dual, mr, true>( \
      const device uint32_t*, const device uint8_t*, const device bfloat16_t*, const device int*, device bfloat16_t*, \
      constant DsXArgs&, const device uint32_t*, const device uint8_t*, device bfloat16_t*, uint3, uint, uint);
DS_XQMV_INSTS("ds_xqmv_fast_mxfp4_s", true, false, 8) DS_XQMV_INSTS("ds_xqmv_mxfp4_s", false, false, 8)
DS_XQMV_INSTS("ds_xqmv2_fast_mxfp4_s", true, true, 8) DS_XQMV_INSTS("ds_xqmv2_mxfp4_s", false, true, 8)
DS_XQMV_INSTS("ds_xqmv_fast_mxfp4_m4_s", true, false, 4) DS_XQMV_INSTS("ds_xqmv_mxfp4_m4_s", false, false, 4)
DS_XQMV_INSTS("ds_xqmv2_fast_mxfp4_m4_s", true, true, 4) DS_XQMV_INSTS("ds_xqmv2_mxfp4_m4_s", false, true, 4)
DS_XQMV_INSTS("ds_xqmv_fast_mxfp4_m2_s", true, false, 2) DS_XQMV_INSTS("ds_xqmv_mxfp4_m2_s", false, false, 2)
DS_XQMV_INSTS("ds_xqmv2_fast_mxfp4_m2_s", true, true, 2) DS_XQMV_INSTS("ds_xqmv2_mxfp4_m2_s", false, true, 2)


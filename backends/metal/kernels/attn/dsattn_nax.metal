// dsattn_nax.metal: DeepSeek V4 / V4.1 prefill sparse attention (window rows + indexer top-k pooled rows) on the
// tensor units. The kernel body is oMLX 0.8.0's omlx/patches/deepseek_v4/sparse_attention_nax.py _SOURCE, copied
// unchanged except: parameters come from a struct, and OT = 1 writes the output token-major [L, H, 512] (inferd's
// layout) instead of heads-major. Copyright 2025 oMLX contributors (https://github.com/jundot/omlx), Apache License 2.0
// (third_party/omlx/LICENSE; source and changes: third_party/omlx/README). Modified as described here.
// Grid: threadgroups (L, H / 32), 256 threads.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

struct DsNaxAttnArgs { int offset, W, ratio, NP, NS, L, K, H; float scale; };
template <typename T, int QT, int PLO, int OT, typename PT = half>
[[kernel]] void ds_attn_nax(device const T* q [[buffer(0)]], device const T* kv [[buffer(1)]], device const T* pooled [[buffer(2)]],
                            device const uint* topk [[buffer(3)]], device const float* sinks [[buffer(4)]],
                            device T* out [[buffer(5)]], constant DsNaxAttnArgs& params [[buffer(6)]],
                            uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                            uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                            uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {

    constexpr int D = 512;
    constexpr int BK = 128;
    const int offset = params.offset;
    const int W = params.W;
    const int ratio = params.ratio;
    const int NP = params.NP;
    const int NS = params.NS;
    const int L = params.L;
    const int K = params.K;
    const int H = params.H;
    const int SLOTS = W + K;
    const float scale = params.scale;
    const int qi = int(threadgroup_position_in_grid.x);
    const int hh = int(threadgroup_position_in_grid.y);
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tid = sg * 32 + lane;
    const int hg = int(sg) / 4;
    const int j4 = int(sg) % 4;   // QK + softmax: slot quarter; PV: dim quarter
    const int head0 = hh * 32 + hg * 16;

    // Visible rows of this query: local rows j0 .. j0 + n_local - 1 of the
    // KV buffer (row 0 is absolute position base), pooled rows < pvis.
    const int p_abs = offset + qi;
    const int base = offset + L - NS;
    const int j0 = max(base, p_abs - W + 1) - base;
    const int n_local = p_abs - base - j0 + 1;
    const int pvis = min((p_abs + 1) / ratio, NP);

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);
    // Lanes with fn == 0: one per row (fm) of a fragment after the
    // xor-1 / xor-8 row reductions.
    const bool row_writer = (lane & 9u) == 0u;

    threadgroup int sel[2][BK];
    threadgroup int live[2][BK / 32];
    threadgroup float red_max[2][4][16];
    threadgroup float red_sum[2][4][16];
    // P pieces per (head group, 16-slot step, lane): the 8 values of the
    // lane's fragment slots (rows fm, fm + 8 x slots fn .. fn + 3).
    threadgroup PT p_hi[2][BK / 16][32 * 8];  // (p20-ds: PT = P's type, half as oMLX, or bfloat for the bf16 hi/lo split)
    threadgroup PT p_lo[2][BK / 16][32 * 8];

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 16, false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        16, 32, 16, false, false, true,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    auto pa = pv_op.template get_left_input_cooperative_tensor<PT, T, float>();
    auto pm = pv_op.template get_left_input_cooperative_tensor<PT, T, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<PT, T, float>();
    auto o0 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o1 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o2 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    auto o3 = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(pa)>, metal::remove_addrspace_t<decltype(pb)>, float>();
    for (short e = 0; e < 16; ++e) {
        o0[e] = 0.0f;
        o1[e] = 0.0f;
        o2[e] = 0.0f;
        o3[e] = 0.0f;
    }
    float m_run[2] = {-INFINITY, -INFINITY};
    float l_run[2] = {0.0f, 0.0f};

    const device T* qr0 = q + (QT ? ulong(qi) * H + head0 + fm
                                  : ulong(head0 + fm) * L + qi) * D + fn;
    const device T* qr1 = q + (QT ? ulong(qi) * H + head0 + fm + 8
                                  : ulong(head0 + fm + 8) * L + qi) * D + fn;

    // Slot s of the query: window row s for s < W, then top-k entry s - W.
    auto stage = [&](int t, int b) {
        if (tid < uint(BK)) {
            const int slot = t * BK + int(tid);
            int row = -1;
            if (slot < W) {
                row = slot < n_local ? j0 + slot : -1;
            } else if (slot < SLOTS) {
                const uint idx = topk[ulong(qi) * K + slot - W];
                row = idx < uint(pvis) ? int(idx) : -1;
            }
            sel[b][tid] = row;
            const bool any_live = simd_any(row >= 0);
            if (lane == 0) {
                live[b][sg] = any_live ? 1 : 0;
            }
        }
    };

    const int n_tiles = (SLOTS + BK - 1) / BK;
    stage(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t = 0; t < n_tiles; ++t) {
        const int buf = t & 1;
        const int tile_slots = min(BK, SLOTS - t * BK);
        // A tile without a visible slot leaves the running state unchanged
        // (uniform across the threadgroup).
        if ((live[buf][0] | live[buf][1] | live[buf][2] | live[buf][3]) == 0) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t + 1 < n_tiles) {
                stage(t + 1, buf ^ 1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        // ---- S = Q K^T for slot quarter j4 (16 heads x 32 slots).
        auto qa = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
        auto kb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
        auto sc = qk_op.template get_destination_cooperative_tensor<
            metal::remove_addrspace_t<decltype(qa)>, metal::remove_addrspace_t<decltype(kb)>, float>();
        for (short e = 0; e < 16; ++e) {
            sc[e] = 0.0f;
        }
        if (j4 * 32 < tile_slots) {
            const device T* kr[2][2];
            for (short tn = 0; tn < 2; ++tn) {
                for (short i = 0; i < 2; ++i) {
                    const int k = j4 * 32 + tn * 16 + fm + i * 8;
                    const int row = sel[buf][k];
                    const device T* src = t * BK + k < W ? kv : pooled;
                    kr[tn][i] = src + ulong(max(row, 0)) * D + fn;
                }
            }
            _Pragma("clang loop unroll_count(4)")
            for (short kk = 0; kk < D; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    qa[j] = qr0[kk + j];
                    qa[4 + j] = qr1[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 4; ++j) {
                            kb[tn * 8 + i * 4 + j] = kr[tn][i][kk + j];
                        }
                    }
                }
                qk_op.run(qa, kb, sc);
            }
        }
        bool ok[2][4];
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                ok[tn][j] = sel[buf][j4 * 32 + tn * 16 + fn + j] >= 0;
            }
        }
        // Partial row max of the raw scores over the quarter (scale > 0 and
        // rounding is monotonic: max(s) * c == max(s * c) bitwise).
        float pmx[2];
        for (short i = 0; i < 2; ++i) {
            float m = -INFINITY;
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    m = ok[tn][j] ? max(m, float(sc[tn * 8 + i * 4 + j])) : m;
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            pmx[i] = m;
        }
        if (row_writer) {
            red_max[hg][j4][fm] = pmx[0];
            red_max[hg][j4][fm + 8] = pmx[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t + 1 < n_tiles) {
            stage(t + 1, buf ^ 1);
        }

        // ---- Tile row max (the same value in the 4 simdgroups of the group).
        // The tile has a visible slot, so it is finite.
        float factor[2];
        float mnew[2];
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float m = max(max(red_max[hg][0][r], red_max[hg][1][r]),
                                max(red_max[hg][2][r], red_max[hg][3][r]));
            mnew[i] = max(m_run[i], m * scale);
            factor[i] = m_run[i] == -INFINITY ? 0.0f : exp(m_run[i] - mnew[i]);
            m_run[i] = mnew[i];
        }
        // ---- P of this quarter, once: exp, fp16 hi + lo pieces, row sums.
        float rs[2] = {0.0f, 0.0f};
        for (short tn = 0; tn < 2; ++tn) {
            vec<PT, 8> h, lo;
            for (short i = 0; i < 2; ++i) {
                for (short j = 0; j < 4; ++j) {
                    const float e = ok[tn][j]
                        ? exp(float(sc[tn * 8 + i * 4 + j]) * scale - mnew[i])
                        : 0.0f;
                    const PT hi = PT(e);
                    h[i * 4 + j] = hi;
                    lo[i * 4 + j] = PLO ? PT(e - float(hi)) : PT(0.0f);
                    rs[i] += e;
                }
            }
            const int ks = j4 * 2 + tn;
            *(threadgroup vec<PT, 8>*)(&p_hi[hg][ks][lane * 8]) = h;
            if (PLO) {
                *(threadgroup vec<PT, 8>*)(&p_lo[hg][ks][lane * 8]) = lo;
            }
        }
        for (short i = 0; i < 2; ++i) {
            rs[i] += simd_shuffle_xor(rs[i], ushort(1));
            rs[i] += simd_shuffle_xor(rs[i], ushort(8));
        }
        if (row_writer) {
            red_sum[hg][j4][fm] = rs[0];
            red_sum[hg][j4][fm + 8] = rs[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ---- O = O * factor + P V for dim quarter j4 over the whole tile.
        // (factor == 1 exactly for every row of the simdgroup: O * 1 == O.)
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            for (short e = 0; e < 16; ++e) {
                const float f = factor[(e >> 2) & 1];
                o0[e] *= f;
                o1[e] *= f;
                o2[e] *= f;
                o3[e] *= f;
            }
        }
        for (short i = 0; i < 2; ++i) {
            const int r = fm + i * 8;
            const float tsum = ((red_sum[hg][0][r] + red_sum[hg][1][r]) + red_sum[hg][2][r]) + red_sum[hg][3][r];
            l_run[i] = l_run[i] * factor[i] + tsum;
        }
        const int n_ks = (tile_slots + 15) / 16;
        for (short ks = 0; ks < n_ks; ++ks) {
            const vec<PT, 8> h = *(const threadgroup vec<PT, 8>*)(&p_hi[hg][ks][lane * 8]);
            for (short e = 0; e < 8; ++e) {
                pa[e] = h[e];
            }
            if (PLO) {
                const vec<PT, 8> lo = *(const threadgroup vec<PT, 8>*)(&p_lo[hg][ks][lane * 8]);
                for (short e = 0; e < 8; ++e) {
                    pm[e] = lo[e];
                }
            }
            const int k0 = ks * 16 + fm;
            const int k1 = ks * 16 + fm + 8;
            const device T* v0 = (t * BK + k0 < W ? kv : pooled)
                + ulong(max(sel[buf][k0], 0)) * D + j4 * 128 + fn;
            const device T* v1 = (t * BK + k1 < W ? kv : pooled)
                + ulong(max(sel[buf][k1], 0)) * D + j4 * 128 + fn;
            for (short np = 0; np < 4; ++np) {
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        pb[tn * 8 + j] = v0[np * 32 + tn * 16 + j];
                        pb[tn * 8 + 4 + j] = v1[np * 32 + tn * 16 + j];
                    }
                }
                if (np == 0) {
                    pv_op.run(pa, pb, o0);
                    if (PLO) {
                        pv_op.run(pm, pb, o0);
                    }
                } else if (np == 1) {
                    pv_op.run(pa, pb, o1);
                    if (PLO) {
                        pv_op.run(pm, pb, o1);
                    }
                } else if (np == 2) {
                    pv_op.run(pa, pb, o2);
                    if (PLO) {
                        pv_op.run(pm, pb, o2);
                    }
                } else {
                    pv_op.run(pa, pb, o3);
                    if (PLO) {
                        pv_op.run(pm, pb, o3);
                    }
                }
            }
        }
    }

    for (short i = 0; i < 2; ++i) {
        const int head = head0 + fm + i * 8;
        // With no visible slot m_run is -inf: the sink term is +inf and the
        // row is zero, as in the native kernel.
        const float denom = l_run[i] + exp(float(sinks[head]) - m_run[i]);
        const float inv = denom == 0.0f ? 0.0f : 1.0f / denom;
        device T* orow = out + (OT ? (ulong(qi) * H + head) : (ulong(head) * L + qi)) * D + j4 * 128 + fn;  // inferd: OT
        for (short tn = 0; tn < 2; ++tn) {
            for (short j = 0; j < 4; ++j) {
                const short e = tn * 8 + i * 4 + j;
                orow[tn * 16 + j] = T(o0[e] * inv);
                orow[32 + tn * 16 + j] = T(o1[e] * inv);
                orow[64 + tn * 16 + j] = T(o2[e] * inv);
                orow[96 + tn * 16 + j] = T(o3[e] * inv);
            }
        }
    }
}
template [[host_name("ds_attn_nax")]] [[kernel]] void ds_attn_nax<bfloat, 1, 0, 1>(device const bfloat*, device const bfloat*,
    device const bfloat*, device const uint*, device const float*, device bfloat*, constant DsNaxAttnArgs&, uint3, uint, uint);
template [[host_name("ds_attn_nax_plo")]] [[kernel]] void ds_attn_nax<bfloat, 1, 1, 1>(device const bfloat*, device const bfloat*,
    device const bfloat*, device const uint*, device const float*, device bfloat*, constant DsNaxAttnArgs&, uint3, uint, uint);
// p20-ds: P as a bf16 hi + lo pair (the P25 HiLo split): fp32 range, 16 mantissa bits.
template [[host_name("ds_attn_nax_hl")]] [[kernel]] void ds_attn_nax<bfloat, 1, 1, 1, bfloat>(device const bfloat*, device const bfloat*,
    device const bfloat*, device const uint*, device const float*, device bfloat*, constant DsNaxAttnArgs&, uint3, uint, uint);

// ds_index_nax: DeepSeek V4.1 indexer scores on the tensor units, score[s, p] = sum_h relu(q[s, h] . k[p]) * w[s, h]
// (32 heads x 128), masked keys -inf. The body is oMLX 0.8.0's omlx/patches/glm_moe_dsa/indexer_nax.py _SOURCE
// (the kernel oMLX's DeepSeek V4.1 prefill also uses), copied unchanged except: parameters from a struct, masked keys
// always -inf. Copyright 2025 oMLX contributors, Apache License 2.0 (third_party/omlx/LICENSE, README).
// Grid: threadgroups (ceil(P / 64), ceil(S / 64)), 128 threads (WM = WN = 2).
struct DsIdxNaxArgs { int S, P, before, pool_len, ratio, H; };
template <typename T, typename O, int ROUNDED, int WM, int WN>
[[kernel]] void ds_index_nax(device const T* q [[buffer(0)]], device const T* k [[buffer(1)]], device const float* w [[buffer(2)]],
                             device O* out [[buffer(3)]], constant DsIdxNaxArgs& params [[buffer(4)]],
                             uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]],
                             uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                             uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {

    constexpr int D = 128;
    const int S = params.S;
    const int P = params.P;
    const int before = params.before;
    const int pool_len = params.pool_len;
    const int ratio = params.ratio;
    const int H = params.H;
    const int q_row_stride = H * D;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int sm = int(threadgroup_position_in_grid.y) * (32 * WM) + int(sg / WN) * 32;
    const int sn = int(threadgroup_position_in_grid.x) * (32 * WN) + int(sg % WN) * 32;

    const short qid = short(lane >> 2);
    const short fm = short((qid & 4) | ((lane >> 1) & 3));
    const short fn = short(((qid & 2) | (lane & 1)) * 4);

    // Every score of the block is masked when its first pooled key is not
    // yet complete for the block's last query row.
    const int s_last = min(sm + 31, S - 1);
    const bool live = sm < S && sn < P && sn < pool_len &&
        (sn + 1) * ratio - 1 <= before + s_last;

    float acc[2][16];
    for (short a = 0; a < 2; ++a) {
        for (short e = 0; e < 16; ++e) {
            acc[a][e] = 0.0f;
        }
    }

    int qrow[2][2];
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            qrow[tm][i] = min(sm + tm * 16 + fm + i * 8, S - 1);
        }
    }

    if (live) {
        constexpr auto desc = matmul2d_descriptor(
            16, 32, 16, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroup> op;

        int krow[2][2];
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                krow[tn][i] = min(sn + tn * 16 + fm + i * 8, P - 1);
            }
        }
        const device T* kbase[2][2];
        for (short tn = 0; tn < 2; ++tn) {
            for (short i = 0; i < 2; ++i) {
                kbase[tn][i] = k + ulong(krow[tn][i]) * D + fn;
            }
        }

        for (int h = 0; h < H; ++h) {
            auto ct_a0 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_a1 = op.template get_left_input_cooperative_tensor<T, T, float>();
            auto ct_b = op.template get_right_input_cooperative_tensor<T, T, float>();
            auto c0 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            auto c1 = op.template get_destination_cooperative_tensor<
                metal::remove_addrspace_t<decltype(ct_a0)>,
                metal::remove_addrspace_t<decltype(ct_b)>, float>();
            for (short e = 0; e < 16; ++e) {
                c0[e] = 0.0f;
                c1[e] = 0.0f;
            }
            const device T* a00 = q + ulong(qrow[0][0]) * q_row_stride + h * D + fn;
            const device T* a01 = q + ulong(qrow[0][1]) * q_row_stride + h * D + fn;
            const device T* a10 = q + ulong(qrow[1][0]) * q_row_stride + h * D + fn;
            const device T* a11 = q + ulong(qrow[1][1]) * q_row_stride + h * D + fn;
            for (short kk = 0; kk < D; kk += 16) {
                for (short j = 0; j < 4; ++j) {
                    ct_a0[j] = a00[kk + j];
                    ct_a0[4 + j] = a01[kk + j];
                    ct_a1[j] = a10[kk + j];
                    ct_a1[4 + j] = a11[kk + j];
                }
                for (short tn = 0; tn < 2; ++tn) {
                    for (short i = 0; i < 2; ++i) {
                        for (short j = 0; j < 4; ++j) {
                            ct_b[tn * 8 + i * 4 + j] = kbase[tn][i][kk + j];
                        }
                    }
                }
                op.run(ct_a0, ct_b, c0);
                op.run(ct_a1, ct_b, c1);
            }
            // relu * head weight in fp32, heads accumulated in order.
            for (short i = 0; i < 2; ++i) {
                const float w0 = float(w[ulong(qrow[0][i]) * H + h]);
                const float w1 = float(w[ulong(qrow[1][i]) * H + h]);
                for (short tn = 0; tn < 2; ++tn) {
                    for (short j = 0; j < 4; ++j) {
                        const short e = tn * 8 + i * 4 + j;
                        const float s0 = ROUNDED ? float(T(c0[e])) : float(c0[e]);
                        const float s1 = ROUNDED ? float(T(c1[e])) : float(c1[e]);
                        const float p0 = max(s0, 0.0f) * w0;
                        const float p1 = max(s1, 0.0f) * w1;
                        acc[0][e] += ROUNDED ? float(T(p0)) : p0;
                        acc[1][e] += ROUNDED ? float(T(p1)) : p1;
                    }
                }
            }
        }
    }

    const O masked = O(-INFINITY);  // inferd: -inf for masked keys (its host top-k skips them)
    for (short tm = 0; tm < 2; ++tm) {
        for (short i = 0; i < 2; ++i) {
            const int s = sm + tm * 16 + fm + i * 8;
            if (s >= S) {
                continue;
            }
            for (short tn = 0; tn < 2; ++tn) {
                for (short j = 0; j < 4; ++j) {
                    const int p = sn + tn * 16 + fn + j;
                    if (p >= P) {
                        continue;
                    }
                    const bool valid = p < pool_len && (p + 1) * ratio - 1 <= before + s;
                    const float value = acc[tm][tn * 8 + i * 4 + j];
                    out[ulong(s) * P + p] = valid ? O(ROUNDED ? float(T(value)) : value) : masked;
                }
            }
        }
    }
}
template [[host_name("ds_index_nax")]] [[kernel]] void ds_index_nax<bfloat, float, 0, 2, 2>(device const bfloat*, device const bfloat*,
    device const float*, device float*, constant DsIdxNaxArgs&, uint3, uint, uint);

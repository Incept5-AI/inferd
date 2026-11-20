// GLM-5.3 prefill attention: mlx-lm's fused sparse MLA kernel (mlx_lm/kernels/sparse_mla.py, the "tensor_ops" variant,
// mlx-lm git 56230fa02, Copyright (c) 2023 Apple Inc., MIT licence: third_party/mlx-lm/LICENSE and README) adapted to inferd's paged
// latent KV (2026-11-20). Changes from the original: keys/values come from inferd's combined latent rows kc [slot][576]
// (512 latent | 64 roped k_pe) by slot; queries from glm_qa [row][64 heads][576] (absorbed q | q_pe); the selected rows
// per query are slots from glm_idx_slots (-1 = skip) and the key loop stops at the row's own count; the output is
// glm_ol [row][64 heads][512]. Shapes are fixed: R 512, RP 64, TOPK 2048, WN 8 (8 simdgroups, 64 latent columns each),
// bf16 in, float32 accumulation. Fragment layout, online softmax and products are the original's.
// One threadgroup per (query row, 16 heads): grid threadgroups (1, T * 4), 256 threads.
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define SMLA_UNROLL _Pragma("clang loop unroll(full)")
#define SMLA_CONST static constant constexpr const

template <typename F>
METAL_FUNC short2 smla_coord(ushort lane) {
  const short qid = lane >> 2;
  const short fm = (qid & 4) | ((lane >> 1) & 3);
  const short fn = ((qid & 2) | (lane & 1)) * F::kCols;
  return short2{fn, fm};
}

template <typename F, short COLS>
struct SmlaTile {
  SMLA_CONST short kM = 16 / F::kSize;
  SMLA_CONST short kN = COLS / F::kSize;
  SMLA_CONST short kCols = COLS / 4;
  typename F::template frag<float> f[kM][kN];
  METAL_FUNC thread float& at(short r, short c) {
    thread float* v = reinterpret_cast<thread float*>(&f[r / F::kRows][c / F::kCols]);
    return v[(r % F::kRows) * F::kCols + c % F::kCols];
  }
  METAL_FUNC static short col(short c, short fn) { return (c / F::kCols) * F::kSize + fn + c % F::kCols; }
};

template <typename F, typename T>
METAL_FUNC void smla_score_step(thread SmlaTile<F, 32>& s, const thread metal::array<const device T*, 2>& q,
                                const thread metal::array<const device T*, F::kKeys>& k, int c) {
  vec<T, F::kQVals> qv[2];
  vec<T, F::kKVals> kv[F::kKeys];
  SMLA_UNROLL for (short i = 0; i < 2; i++) {
    SMLA_UNROLL for (short j = 0; j < F::kQVals; j++) qv[i][j] = q[i][c + j];
  }
  SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
    SMLA_UNROLL for (short j = 0; j < F::kKVals; j++) kv[n][j] = k[n][c + j];
  }
  F::score(s, qv, kv);
}

struct SmlaFrag {
  SMLA_CONST short kSize = 16;
  SMLA_CONST short kRows = 2;
  SMLA_CONST short kCols = 4;
  template <typename U>
  using frag = vec<U, kRows * kCols>;
  SMLA_CONST short kStep = 16;
  SMLA_CONST short kKeys = 4;
  SMLA_CONST short kQVals = 4;
  SMLA_CONST short kKVals = 4;
  METAL_FUNC static short key(short n, short fn, short fm) { return (n / 2) * 16 + fm + 8 * (n % 2); }
  METAL_FUNC static short q_offset(short fn) { return fn; }
  METAL_FUNC static short k_offset(short fn, short fm) { return fn; }
  METAL_FUNC static short out_col(short c, short fn) { return SmlaTile<SmlaFrag, 32>::col(c, fn); }
  template <bool TB, typename AT, typename BT>
  METAL_FUNC static void mma(thread frag<float>& c0, thread frag<float>& c1, const thread frag<AT>& a,
                             const thread frag<BT>& b0, const thread frag<BT>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, TB, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
    auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
    auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>,
                                                              metal::remove_addrspace_t<decltype(cb)>, float>();
    SMLA_UNROLL for (short i = 0; i < 8; i++) {
      ca[i] = a[i];
      cb[i] = b0[i];
      cb[8 + i] = b1[i];
      cc[i] = c0[i];
      cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
    SMLA_UNROLL for (short i = 0; i < 8; i++) {
      c0[i] = cc[i];
      c1[i] = cc[8 + i];
    }
  }
  template <typename T>
  METAL_FUNC static void score(thread SmlaTile<SmlaFrag, 32>& s, const thread vec<T, 4> (&q)[2],
                               const thread vec<T, 4> (&k)[4]) {
    frag<T> a, b0, b1;
    SMLA_UNROLL for (short i = 0; i < 2; i++) {
      SMLA_UNROLL for (short j = 0; j < 4; j++) {
        a[i * 4 + j] = q[i][j];
        b0[i * 4 + j] = k[i][j];
        b1[i * 4 + j] = k[2 + i][j];
      }
    }
    mma<true>(s.f[0][0], s.f[0][1], a, b0, b1);
  }
  template <typename T, short N>
  METAL_FUNC static void accumulate(thread frag<float> (&o)[1][N], short n0, const thread frag<float> (&p)[1],
                                    const thread frag<T> (&v)[2]) {
    mma<false>(o[0][n0], o[0][n0 + 1], p[0], v[0], v[1]);
  }
};

constant constexpr int R = 512, RP = 64, DK = 576, NH = 64, TOPK = 2048, WN = 8;

// Selected cache rows per query row: slot of each visible position (cnt[t] < 0: positions 0..pos) or of each
// selected position (sel[t][i], i < cnt[t]); -1 past the row's count. nk[t] = the count. grid threads (TOPK, T).
kernel void glm_idx_slots(device const int* sel [[buffer(0)]], device const int* cnt [[buffer(1)]],
                          device const int* pos [[buffer(2)]], device const int* tseq [[buffer(3)]],
                          device const int* block_table [[buffer(4)]], device int* idx [[buffer(5)]],
                          device int* nk [[buffer(6)]], constant int& max_blocks [[buffer(7)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const int i = gid.x, t = gid.y, c = cnt[t];
  const int n = c < 0 ? pos[t] + 1 : c;
  int r = -1;
  if (i < n) {
    const int p = c < 0 ? i : sel[(size_t)t * TOPK + i];
    r = block_table[tseq[t] * max_blocks + p / 32] * 32 + p % 32;
  }
  idx[(size_t)t * TOPK + i] = r;
  if (i == 0) nk[t] = n;
}

kernel void glm_smla(device const bfloat* qa [[buffer(0)]], device const bfloat* kc [[buffer(1)]],
                     device const int* idx [[buffer(2)]], device const int* nk [[buffer(3)]],
                     device bfloat* ol [[buffer(4)]], constant float& scale [[buffer(5)]],
                     uint2 tgp [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                     ushort gsg [[simdgroup_index_in_threadgroup]]) {
  using T = bfloat;
  using F = SmlaFrag;
  using ScoreTile = SmlaTile<F, 32>;
  using OutTile = SmlaTile<F, R / WN>;
  constexpr int LATW = R / WN;
  constexpr int BLK = 32 * WN;
  constexpr short FE = F::kSize * F::kSize;
  constexpr short FV = FE / 32;
  constexpr short TM = ScoreTile::kM;
  const short g = gsg;
  const int tgid = tgp.y;
  const int qi = tgid / (NH / 16);
  const int h0 = (tgid % (NH / 16)) * 16;
  const short2 sc = smla_coord<F>(lane);
  const short fn = sc.x, fm = sc.y;

  metal::array<const device T*, 2> qrow, prow;
  SMLA_UNROLL for (short i = 0; i < 2; i++) {
    const long row = (long)qi * NH + h0 + fm + 8 * i;
    qrow[i] = qa + row * DK + F::q_offset(fn);
    prow[i] = qa + row * DK + R + F::q_offset(fn);
  }
  OutTile o;
  SMLA_UNROLL for (short i = 0; i < TM; i++) {
    SMLA_UNROLL for (short n = 0; n < OutTile::kN; n++) o.f[i][n] = 0;
  }
  float2 m = float2(-FLT_MAX);
  float2 l = 0;
  threadgroup float pbuf[BLK * 16];
  threadgroup float2 mbuf[WN * 32];
  threadgroup float2 lbuf[WN * 32];
  const device int* ip = idx + (long)qi * TOPK;
  const float sl2 = scale * M_LOG2E_F;
  const int nkeys = nk[qi];

  for (int kb = 0; kb < nkeys; kb += BLK) {
    const int k0 = kb + 32 * g;
    metal::array<const device T*, F::kKeys> kr, kpr;
    SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
      const int r = ip[k0 + F::key(n, fn, fm)];
      const long row = r >= 0 ? r : 0;
      kr[n] = kc + row * DK + F::k_offset(fn, fm);
      kpr[n] = kc + row * DK + R + F::k_offset(fn, fm);
    }
    ScoreTile s;
    SMLA_UNROLL for (short i = 0; i < TM; i++) {
      SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) s.f[i][n] = 0;
    }
    _Pragma("clang loop unroll_count(4)") for (int c = 0; c < R; c += F::kStep) smla_score_step<F, T>(s, qrow, kr, c);
    SMLA_UNROLL for (int c = 0; c < RP; c += F::kStep) smla_score_step<F, T>(s, prow, kpr, c);

    bool valid[ScoreTile::kCols];
    SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) valid[c] = ip[k0 + ScoreTile::col(c, fn)] >= 0;
    float2 rmax = float2(-FLT_MAX);
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
        s.at(r, c) = valid[c] ? s.at(r, c) * sl2 : -FLT_MAX;
        rmax[r] = max(rmax[r], s.at(r, c));
      }
      rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(1)));
      rmax[r] = max(rmax[r], simd_shuffle_xor(rmax[r], ushort(8)));
    }
    mbuf[g * 32 + lane] = rmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 mn = m;
    SMLA_UNROLL for (short w = 0; w < WN; w++) mn = max(mn, mbuf[w * 32 + lane]);
    const float2 fac = float2(fast::exp2(m[0] - mn[0]), fast::exp2(m[1] - mn[1]));
    m = mn;
    float2 rs = 0;
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
        const float p = valid[c] ? fast::exp2(s.at(r, c) - mn[r]) : 0.f;
        s.at(r, c) = p;
        rs[r] += p;
      }
      rs[r] += simd_shuffle_xor(rs[r], ushort(1));
      rs[r] += simd_shuffle_xor(rs[r], ushort(8));
    }
    SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) {
      SMLA_UNROLL for (short i = 0; i < TM; i++) {
        threadgroup float* pw = pbuf + ((g * ScoreTile::kN + n) * TM + i) * FE + lane * FV;
        SMLA_UNROLL for (short e = 0; e < FV; e++) pw[e] = s.f[i][n][e];
      }
    }
    lbuf[g * 32 + lane] = rs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 rsum = 0;
    SMLA_UNROLL for (short w = 0; w < WN; w++) rsum += lbuf[w * 32 + lane];
    l = l * fac + rsum;
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) o.at(r, c) *= fac[r];
    }
    _Pragma("clang loop unroll_count(2)") for (short t = 0; t < BLK / F::kSize; t++) {
      typename F::template frag<float> p[TM];
      SMLA_UNROLL for (short i = 0; i < TM; i++) {
        const threadgroup float* pr = pbuf + (t * TM + i) * FE + lane * FV;
        SMLA_UNROLL for (short e = 0; e < FV; e++) p[i][e] = pr[e];
      }
      const device T* vr[F::kRows];
      SMLA_UNROLL for (short i = 0; i < F::kRows; i++) {
        const int r = ip[kb + t * F::kSize + fm + 8 * i];
        vr[i] = kc + (r >= 0 ? long(r) : 0) * DK + g * LATW;
      }
      SMLA_UNROLL for (short c0 = 0; c0 < OutTile::kCols; c0 += 8) {
        typename F::template frag<T> v[8 / F::kCols];
        SMLA_UNROLL for (short c = 0; c < 8; c++) {
          SMLA_UNROLL for (short i = 0; i < F::kRows; i++) {
            v[c / F::kCols][i * F::kCols + c % F::kCols] = vr[i][F::out_col(c0 + c, fn)];
          }
        }
        F::accumulate(o.f, c0 / F::kCols, p, v);
      }
    }
  }

  SMLA_UNROLL for (short r = 0; r < 2; r++) {
    const float inv = l[r] > 0 ? 1.f / l[r] : 0.f;
    device T* orow = ol + ((long)qi * NH + h0 + fm + 8 * r) * R + g * LATW;
    SMLA_UNROLL for (short c = 0; c < OutTile::kCols; c++) orow[F::out_col(c, fn)] = static_cast<T>(o.at(r, c) * inv);
  }
}

// DSA indexer scores on tensor ops (2026-11-20): sc[r - r0g][j] = sum_h w[r][h] * relu(q_h[r] . k[j]) for a block of
// up to 16 consecutive rows of one sequence (rbs[b] = (first row, rows)) and 256 keys (8 simdgroups x 32 keys); per
// head an 8-step 16x32x16 matmul2d (SmlaFrag above), then relu, the row's head weight (iw, scale included) and a
// running sum. Writes only causal keys (j <= pos[r]) of rows that select (pos[r] + 1 > TOPK); glm_topk reads them.
// grid threadgroups (ceil(keys / 256), blocks), 256 threads. ia = (r0g, stride, qb_stride, iq_off, max_blocks).
struct IdxTcArgs { int r0g, stride, qb_stride, iq_off, max_blocks; };
kernel void glm_idx_score_tc(device const bfloat* qb [[buffer(0)]], device const bfloat* ic [[buffer(1)]],
                             device const float* iw [[buffer(2)]], device float* sc [[buffer(3)]],
                             device const int* block_table [[buffer(4)]], device const int* pos [[buffer(5)]],
                             device const int* tseq [[buffer(6)]], device const int2* rbs [[buffer(7)]],
                             constant IdxTcArgs& a [[buffer(8)]], uint2 tgp [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]], ushort gsg [[simdgroup_index_in_threadgroup]]) {
  using T = bfloat;
  using F = SmlaFrag;
  using ScoreTile = SmlaTile<F, 32>;
  constexpr short TM = ScoreTile::kM;
  const int2 rb = rbs[tgp.y];
  const int r0 = rb.x, nr = rb.y;
  const int seq = tseq[r0], maxpos = pos[r0 + nr - 1];
  const int j0 = (int)tgp.x * 256 + 32 * (int)gsg;
  if (j0 > maxpos) return;
  const short2 cc = smla_coord<F>(lane);
  const short fn = cc.x, fm = cc.y;
  metal::array<const device T*, F::kKeys> kr;
  SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) {
    const int j = j0 + F::key(n, fn, fm);
    const int p = j <= maxpos ? j : 0;
    kr[n] = ic + ((long)block_table[seq * a.max_blocks + p / 32] * 32 + p % 32) * 128 + F::k_offset(fn, fm);
  }
  int rowi[2];
  SMLA_UNROLL for (short i = 0; i < 2; i++) rowi[i] = r0 + min(fm + 8 * i, nr - 1);
  ScoreTile acc;
  SMLA_UNROLL for (short i = 0; i < TM; i++) {
    SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) acc.f[i][n] = 0;
  }
  for (int h = 0; h < 32; h++) {
    metal::array<const device T*, 2> qrow;
    SMLA_UNROLL for (short i = 0; i < 2; i++) qrow[i] = qb + (long)rowi[i] * a.qb_stride + a.iq_off + h * 128 + F::q_offset(fn);
    ScoreTile s;
    SMLA_UNROLL for (short i = 0; i < TM; i++) {
      SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) s.f[i][n] = 0;
    }
    SMLA_UNROLL for (int c = 0; c < 128; c += F::kStep) smla_score_step<F, T>(s, qrow, kr, c);
    const float w0 = iw[rowi[0] * 32 + h], w1 = iw[rowi[1] * 32 + h];
    SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
      acc.at(0, c) += w0 * max(s.at(0, c), 0.f);
      acc.at(1, c) += w1 * max(s.at(1, c), 0.f);
    }
  }
  SMLA_UNROLL for (short r = 0; r < 2; r++) {
    const int ri = fm + 8 * r;
    if (ri >= nr) continue;
    const int row = r0 + ri, pr = pos[row];
    if (pr + 1 <= TOPK) continue;
    device float* out = sc + (long)(row - a.r0g) * a.stride;
    SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) {
      const int j = j0 + ScoreTile::col(c, fn);
      if (j <= pr) out[j] = acc.at(r, c);
    }
  }
}

// Prefill absorb / unembed on tensor ops (2026-11-20), with embed_q / unembed_out dequantized to bf16 once at load
// (glm_dequant_mq below: the same values mlx's quantized_matmul uses). One threadgroup per (16 rows, head), 8
// simdgroups; each simdgroup computes 32 output columns per pass, as Q.K^T in glm_smla (rows = the 16 rows, "keys" =
// the weight's output rows, dims = its input):
//   absorb:  qa[r][h][c]       = sum_d q_nope[r][h][d] * We[h][c][d]   (d < 192, c < 512: 2 passes per simdgroup)
//   unembed: out[r][h*256 + j] = sum_c ol[r][h][c]     * Wu[h][j][c]   (c < 512, j < 256: 1 pass per simdgroup)
// grid threadgroups (ceil(T / 16), 64), 256 threads.
template <int KD, int NOUT, typename OT = bfloat>
METAL_FUNC void glm_rowgemm(const device bfloat* a, long lda, int nrows, const device bfloat* w,
                            device OT* out, long ldo, ushort lane, ushort g) {
  using F = SmlaFrag;
  using ScoreTile = SmlaTile<F, 32>;
  const short2 cc = smla_coord<F>(lane);
  const short fn = cc.x, fm = cc.y;
  metal::array<const device bfloat*, 2> arow;
  SMLA_UNROLL for (short i = 0; i < 2; i++) arow[i] = a + (long)min(fm + 8 * i, nrows - 1) * lda + F::q_offset(fn);
  constexpr int PASSES = NOUT / (8 * 32);
  SMLA_UNROLL for (int ps = 0; ps < PASSES; ps++) {
    const int c0 = (ps * 8 + g) * 32;
    metal::array<const device bfloat*, F::kKeys> wr;
    SMLA_UNROLL for (short n = 0; n < F::kKeys; n++) wr[n] = w + (long)(c0 + F::key(n, fn, fm)) * KD + F::k_offset(fn, fm);
    ScoreTile s;
    SMLA_UNROLL for (short n = 0; n < ScoreTile::kN; n++) s.f[0][n] = 0;
    _Pragma("clang loop unroll_count(4)") for (int c = 0; c < KD; c += F::kStep) smla_score_step<F, bfloat>(s, arow, wr, c);
    SMLA_UNROLL for (short r = 0; r < 2; r++) {
      const int ri = fm + 8 * r;
      if (ri >= nrows) continue;
      SMLA_UNROLL for (short c = 0; c < ScoreTile::kCols; c++) out[(long)ri * ldo + c0 + ScoreTile::col(c, fn)] = OT(s.at(r, c));
    }
  }
}
struct RowGemmArgs { int T, qb_stride; };
kernel void glm_absorb_tc(device const bfloat* qb [[buffer(0)]], device const bfloat* We [[buffer(1)]],
                          device bfloat* qa [[buffer(2)]], constant RowGemmArgs& p [[buffer(3)]],
                          uint2 tgp [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                          ushort g [[simdgroup_index_in_threadgroup]]) {
  const int r0 = tgp.x * 16, h = tgp.y, nr = min(16, p.T - r0);
  glm_rowgemm<192, 512>(qb + (long)r0 * p.qb_stride + h * 256, p.qb_stride, nr, We + (long)h * 512 * 192,
                        qa + ((long)r0 * NH + h) * DK, (long)NH * DK, lane, g);
}
kernel void glm_unembed_tc(device const bfloat* ol [[buffer(0)]], device const bfloat* Wu [[buffer(1)]],
                           device bfloat* out [[buffer(2)]], constant RowGemmArgs& p [[buffer(3)]],
                           uint2 tgp [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                           ushort g [[simdgroup_index_in_threadgroup]]) {
  const int r0 = tgp.x * 16, h = tgp.y, nr = min(16, p.T - r0);
  glm_rowgemm<512, 256>(ol + ((long)r0 * NH + h) * R, (long)NH * R, nr, Wu + (long)h * 256 * 512,
                        out + (long)r0 * NH * 256 + h * 256, (long)NH * 256, lane, g);
}
// The q_pe part of qa (cols 512..575) for prefill steps (glm_absorb writes it inline). grid threads (64, NH, T).
kernel void glm_qpe_copy(device const bfloat* qb [[buffer(0)]], device bfloat* qa [[buffer(1)]],
                         constant RowGemmArgs& p [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
  const int d = gid.x, h = gid.y, t = gid.z;
  qa[((long)t * NH + h) * DK + R + d] = qb[(long)t * p.qb_stride + h * 256 + 192 + d];
}
// MLX affine 4-bit g64 [E][N][K] -> bf16 [E][N][K] (load time). grid threads (K, N, E).
kernel void glm_dequant_mq(device const uint* W [[buffer(0)]], device const bfloat* S [[buffer(1)]],
                           device const bfloat* B [[buffer(2)]], device bfloat* out [[buffer(3)]],
                           constant int2& nk [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
  const int k = gid.x, n = gid.y, e = gid.z, N = nk.x, K = nk.y;
  const long r = (long)e * N + n;
  const uint q = (W[r * (K / 8) + k / 8] >> ((k % 8) * 4)) & 15u;
  out[r * K + k] = bfloat(float(q) * float(S[r * (K / 64) + k / 64]) + float(B[r * (K / 64) + k / 64]));
}

// GLM router for prefill steps: logits[r][e] = xn[r] . Wg[e] in fp32 (config moe_router_dtype float32, as HF), the bf16
// router weight [256][6144] read once per 16 rows instead of once per row (moe_qmv16f). grid threadgroups (ceil(T/16), 1).
struct RouterArgs { int T, H; };
kernel void glm_router_tc(device const bfloat* xn [[buffer(0)]], device const bfloat* Wg [[buffer(1)]],
                          device float* logits [[buffer(2)]], constant RouterArgs& p [[buffer(3)]],
                          uint2 tgp [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                          ushort g [[simdgroup_index_in_threadgroup]]) {
  const int r0 = tgp.x * 16, nr = min(16, p.T - r0);
  glm_rowgemm<6144, 256, float>(xn + (long)r0 * 6144, 6144, nr, Wg, logits + (long)r0 * 256, 256, lane, g);
}

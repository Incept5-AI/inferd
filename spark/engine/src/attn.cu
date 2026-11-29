// Tensor-core paged attention (FA2-style) for Qwen3.8: head_dim 256, GQA 24:4, bf16 KV in 64-token pages.
// One kernel serves decode (1 token/seq), speculative verify (T tokens/seq) and prefill chunks: a CTA owns one
// (sequence, kv head) and up to 64 "rows", a row being (token, q head within the group of 6), so all rows sharing a
// KV head read each K/V tile once. Long key ranges are split across CTAs and merged by attn_combine.
#include "attn.h"

#include "model.h"

#include <cuda_fp16.h>
#include <type_traits>

namespace {
constexpr int D = ATT_D, G = ATT_QH / ATT_KVH;  // 256, 6
constexpr int ROWS = 64, KT = 32, NW = 4;       // rows per CTA, keys per tile, warps
constexpr int ROWB = D * 2;                     // bytes per smem row (512)
constexpr int SMEM = ROWS * ROWB + 2 * 2 * KT * ROWB;  // Q + 2 stages x (K + V) = 96 KiB

__device__ __forceinline__ uint32_t swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                    uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *(uint32_t*)&v;
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src, bool ok) {
  int sz = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// FP8: K/V pages hold e4m3 (value = q * scale); tiles land in a staging area via cp.async and are widened to bf16
// in the mma tile layout; kscale folds into the softmax scale, vscale into the output.
template <bool FP8>
__global__ void __launch_bounds__(NW * 32, 1)
    attn_fa_kernel(StepDev sd, const AttnItem* items, const bf16* __restrict__ q, const bf16* __restrict__ qkv,
                   const void* __restrict__ kc_, const void* __restrict__ vc_, bf16* __restrict__ out,
                   float* __restrict__ part_o, float* __restrict__ part_ml, float kscale, float vscale,
                   const uint32_t* __restrict__ sel, const int* __restrict__ nbr, int selw) {
  using KVT = typename std::conditional<FP8, uint8_t, bf16>::type;
  const KVT* kc = (const KVT*)kc_;
  const KVT* vc = (const KVT*)vc_;
  extern __shared__ __align__(128) uint8_t smem[];
  const AttnItem it = items[blockIdx.x];
  if (it.nrows <= 0) return;  // padding entry (Attention::pad_to)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int slot = sd.seq_slot[it.seq], r0 = sd.seq_row0[it.seq], ctx0 = sd.seq_ctx0[it.seq];
  const int* bt = sd.block_table + (size_t)slot * sd.max_pages;
  const uint32_t sQ = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sK0 = sQ + ROWS * ROWB;  // stage s: K at sK0 + s*2*KT*ROWB, V right after K

  // ---- load Q tile (rows it.row0 .. +nrows), zero-fill the rest
  for (int i = tid; i < ROWS * (D / 8); i += NW * 32) {
    int r = i / (D / 8), c = i % (D / 8);
    uint32_t dst = sQ + swz(r, c);
    if (r < it.nrows) {
      int gr = it.row0 + r, tok = gr / G, hh = it.kvh * G + gr % G;
      cp16(dst, q + ((size_t)(r0 + tok) * ATT_QH + hh) * D + c * 8);
    } else {
      *(int4*)(smem + (dst - sQ)) = make_int4(0, 0, 0, 0);
    }
  }
  // bf16: stage s = K at sK0 + s*2*KT*ROWB, V after it. fp8: staging (2 stages x (K8, V8) of KT*D bytes) after the
  // single bf16 K/V tile pair.
  const uint32_t sStage = sK0 + 2 * KT * ROWB;
  // A key tile is 8 slots of 4 consecutive keys (one QSA block each): blk[i] = block index, -1 = empty (zero-filled).
  auto load_kv = [&](int stage, const int* blk) {
    if constexpr (FP8) {
      uint32_t sK8 = sStage + stage * 2 * KT * D, sV8 = sK8 + KT * D;
      for (int i = tid; i < KT * D / 16; i += NW * 32) {
        int r = i / (D / 16), c = i % (D / 16), b = blk[r >> 2];
        int key = b * 4 + (r & 3), page = bt[max(key, 0) / PAGE], off = max(key, 0) % PAGE;
        size_t o = (((size_t)page * ATT_KVH + it.kvh) * PAGE + off) * D + c * 16;
        cp16z(sK8 + i * 16, kc + o, b >= 0);
        cp16z(sV8 + i * 16, vc + o, b >= 0);
      }
    } else {
      uint32_t sK = sK0 + stage * 2 * KT * ROWB, sV = sK + KT * ROWB;
      for (int i = tid; i < KT * (D / 8); i += NW * 32) {
        int r = i / (D / 8), c = i % (D / 8), b = blk[r >> 2];
        int key = b * 4 + (r & 3), page = bt[max(key, 0) / PAGE], off = max(key, 0) % PAGE;
        size_t o = (((size_t)page * ATT_KVH + it.kvh) * PAGE + off) * D + c * 8;
        cp16z(sK + swz(r, c), kc + o, b >= 0);
        cp16z(sV + swz(r, c), vc + o, b >= 0);
      }
    }
  };
  // fp8 staging -> bf16 swizzled tiles (16 fp8 = two 8-element chunks per item)
  auto widen = [&](int stage) {
    const uint8_t* st8 = smem + (sStage - sQ) + stage * 2 * KT * D;
    for (int i = tid; i < 2 * KT * D / 16; i += NW * 32) {
      int isv = i >= KT * D / 16, j = isv ? i - KT * D / 16 : i;
      int r = j / (D / 16), c16 = j % (D / 16);
      int4 raw = *(const int4*)(st8 + (isv ? KT * D : 0) + (size_t)j * 16);
      const __nv_fp8x2_storage_t* pr = (const __nv_fp8x2_storage_t*)&raw;
      uint32_t w[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(pr[e], __NV_E4M3);
        float2 f2 = __half22float2(*(__half2*)&h2);
        w[e] = pack_bf16(f2.x, f2.y);
      }
      uint8_t* dst = smem + (sK0 - sQ) + (isv ? KT * ROWB : 0);
      *(int4*)(dst + swz(r, c16 * 2)) = make_int4(w[0], w[1], w[2], w[3]);
      *(int4*)(dst + swz(r, c16 * 2 + 1)) = make_int4(w[4], w[5], w[6], w[7]);
    }
  };
  const int ntiles = (it.kend - it.kbeg + KT - 1) / KT;
  // QSA sparse selection (sel != null): a row sees key k iff k's 4-block is in its top-512 bitmap, or the row is dense
  // (nbr < 0), or k lies past the row's complete blocks (tail). Sparse CTAs gather only the union of their rows'
  // visible blocks, 8 per tile, so a decode row reads ~2k keys whatever the context length.
  const int tok_lo = it.row0 / G, tok_hi = (it.row0 + it.nrows - 1) / G;
  bool sparse = false;
  if (sel)
    for (int tk = tok_lo; tk <= tok_hi; tk++) sparse |= nbr[r0 + tk] >= 0;
  auto vis_word = [&](int tok, int w) -> uint32_t {  // blocks 32w..32w+31 visible to token tok
    int nb = nbr[r0 + tok];
    if (nb < 0) return ~0u;
    uint32_t b = sel[(size_t)(r0 + tok) * selw + w];
    int tail = nb - w * 32;
    if (tail < 32) b |= tail <= 0 ? ~0u : (~0u << tail);
    return b;
  };
  const int blo = it.kbeg >> 2, bhi = (it.kend - 1) >> 2;  // block range of this item (inclusive)
  const int wend = (bhi >> 5) + 1;
  auto union_word = [&](int w) -> uint32_t {
    uint32_t u = 0;
    for (int tk = tok_lo; tk <= tok_hi; tk++) u |= vis_word(tk, w);
    if (w == (blo >> 5)) u &= ~0u << (blo & 31);
    if (w == (bhi >> 5) && (bhi & 31) != 31) u &= (2u << (bhi & 31)) - 1;
    return u;
  };
  int dnext = 0, wcur = blo >> 5;
  uint32_t mcur = sparse ? union_word(wcur) : 0u;
  auto fill = [&](int* blk) -> bool {  // next tile's blocks; false when exhausted
    if (!sparse) {
      if (dnext >= ntiles) return false;
      int b0 = (it.kbeg + dnext * KT) >> 2;
      dnext++;
#pragma unroll
      for (int i = 0; i < KT / 4; i++) blk[i] = b0 + i;
      return true;
    }
    int n = 0;
    while (n < KT / 4) {
      while (!mcur && ++wcur < wend) mcur = union_word(wcur);
      if (!mcur) break;
      int bit = __ffs(mcur) - 1;
      mcur &= mcur - 1;
      blk[n++] = wcur * 32 + bit;
    }
    for (int i = n; i < KT / 4; i++) blk[i] = -1;
    return n > 0;
  };
  int cblk[KT / 4], nblk[KT / 4];
  bool have = fill(cblk);
  if (have) load_kv(0, cblk);
  cp_commit();

  // per-lane row positions (rows g and g+8 of this warp's 16-row slice)
  const int wr = warp * 16;
  int pos_a = -1, pos_b = -1;
  {
    int ra = wr + g, rb = wr + g + 8;
    if (ra < it.nrows) pos_a = ctx0 + (it.row0 + ra) / G;
    if (rb < it.nrows) pos_b = ctx0 + (it.row0 + rb) / G;
  }
  const bool warp_active = wr < it.nrows;
  float o[D / 8][4];
#pragma unroll
  for (int n = 0; n < D / 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
  const float sl2 = (1.f / 16.f) * 1.44269504f * (FP8 ? kscale : 1.f);  // softmax scale * log2(e) (* k scale)

  const int tok_a = (wr + g < it.nrows) ? (it.row0 + wr + g) / G : -1;
  const int tok_b = (wr + g + 8 < it.nrows) ? (it.row0 + wr + g + 8) / G : -1;
  for (int ti = 0; have; ti++) {
    const bool hn = fill(nblk);
    if (hn) load_kv((ti + 1) & 1, nblk);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    if constexpr (FP8) {
      widen(ti & 1);
      __syncthreads();
    }
    // per-row visibility of the 8 slots (sparse) and each lane's key positions
    uint32_t bits_a = 0xFFu, bits_b = 0xFFu;
    if (sparse) {
      bits_a = bits_b = 0u;
#pragma unroll
      for (int i = 0; i < KT / 4; i++) {
        int b = cblk[i];
        if (b < 0) continue;
        if (tok_a >= 0 && ((vis_word(tok_a, b >> 5) >> (b & 31)) & 1u)) bits_a |= 1u << i;
        if (tok_b >= 0 && ((vis_word(tok_b, b >> 5) >> (b & 31)) & 1u)) bits_b |= 1u << i;
      }
    }
    int kpos[KT / 8];  // key of this lane's first column in each n8 block (slot 2n + (t4 >> 1))
#pragma unroll
    for (int n = 0; n < KT / 8; n++) {
      int b = (t4 >> 1) ? cblk[2 * n + 1] : cblk[2 * n];
      kpos[n] = b < 0 ? (1 << 30) : b * 4 + ((2 * t4) & 3);
    }
#pragma unroll
    for (int i = 0; i < KT / 4; i++) cblk[i] = nblk[i];
    have = hn;
    const uint32_t sK = FP8 ? sK0 : sK0 + (ti & 1) * 2 * KT * ROWB, sV = sK + KT * ROWB;
    if (warp_active) {
      // S = Q K^T : 16 rows x 32 keys
      float s[KT / 8][4];
#pragma unroll
      for (int n = 0; n < KT / 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < D / 16; kk++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(sQ + swz(wr + (lane & 15), kk * 2 + (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
        for (int np = 0; np < KT / 16; np++) {
          uint32_t b0, b1, b2, b3;
          int key = np * 16 + (lane >> 4) * 8 + (lane & 7);
          ldsm_x4(sK + swz(key, kk * 2 + ((lane >> 3) & 1)), b0, b1, b2, b3);
          mma(s[2 * np], a0, a1, a2, a3, b0, b1);
          mma(s[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
      // mask + online softmax (masked = -inf; a row with nothing valid yet keeps m = -inf)
      float mx_a = m_a, mx_b = m_b;
#pragma unroll
      for (int n = 0; n < KT / 8; n++) {
        int key = kpos[n];
        int slot = 2 * n + (t4 >> 1);  // keys key, key+1 share this 4-block slot
        bool va = (bits_a >> slot) & 1u, vb = (bits_b >> slot) & 1u;
        s[n][0] = (!va || key > pos_a || key >= it.kend) ? -INFINITY : s[n][0] * sl2;
        s[n][1] = (!va || key + 1 > pos_a || key + 1 >= it.kend) ? -INFINITY : s[n][1] * sl2;
        s[n][2] = (!vb || key > pos_b || key >= it.kend) ? -INFINITY : s[n][2] * sl2;
        s[n][3] = (!vb || key + 1 > pos_b || key + 1 >= it.kend) ? -INFINITY : s[n][3] * sl2;
        mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
        mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
      }
      mx_a = fmaxf(mx_a, __shfl_xor_sync(~0u, mx_a, 1));
      mx_a = fmaxf(mx_a, __shfl_xor_sync(~0u, mx_a, 2));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(~0u, mx_b, 1));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(~0u, mx_b, 2));
      const float ua = mx_a == -INFINITY ? 0.f : mx_a, ub = mx_b == -INFINITY ? 0.f : mx_b;
      float ca = exp2f(m_a - ua), cb = exp2f(m_b - ub);
      m_a = mx_a;
      m_b = mx_b;
      float ps_a = 0.f, ps_b = 0.f;
      uint32_t pa[KT / 8][2];
#pragma unroll
      for (int n = 0; n < KT / 8; n++) {
        float p0 = exp2f(s[n][0] - ua), p1 = exp2f(s[n][1] - ua);
        float p2 = exp2f(s[n][2] - ub), p3 = exp2f(s[n][3] - ub);
        ps_a += p0 + p1;
        ps_b += p2 + p3;
        pa[n][0] = pack_bf16(p0, p1);
        pa[n][1] = pack_bf16(p2, p3);
      }
      l_a = l_a * ca + ps_a;
      l_b = l_b * cb + ps_b;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        o[n][0] *= ca;
        o[n][1] *= ca;
        o[n][2] *= cb;
        o[n][3] *= cb;
      }
      // O += P V : P as A (16 x 32 keys), V via ldmatrix.trans
#pragma unroll
      for (int kk = 0; kk < KT / 16; kk++) {
        uint32_t a0 = pa[2 * kk][0], a1 = pa[2 * kk][1], a2 = pa[2 * kk + 1][0], a3 = pa[2 * kk + 1][1];
#pragma unroll
        for (int np = 0; np < D / 16; np++) {
          uint32_t b0, b1, b2, b3;
          int key = kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
          ldsm_x4_t(sV + swz(key, np * 2 + (lane >> 4)), b0, b1, b2, b3);
          mma(o[2 * np], a0, a1, a2, a3, b0, b1);
          mma(o[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
    __syncthreads();
  }
  if (!warp_active) return;
  if constexpr (FP8) {
#pragma unroll
    for (int n = 0; n < D / 8; n++) o[n][0] *= vscale, o[n][1] *= vscale, o[n][2] *= vscale, o[n][3] *= vscale;
  }
  // row sums across the quad
  l_a += __shfl_xor_sync(~0u, l_a, 1);
  l_a += __shfl_xor_sync(~0u, l_a, 2);
  l_b += __shfl_xor_sync(~0u, l_b, 1);
  l_b += __shfl_xor_sync(~0u, l_b, 2);
  const int ra = wr + g, rb = wr + g + 8;
  const int RW = ATT_RW;  // qkv row width (gate lives there)
#pragma unroll  // static o[][half * 2] index: a runtime one put all of o in local memory (development notes S-c3)
  for (int half = 0; half < 2; half++) {
    int r = half ? rb : ra;
    if (r >= it.nrows) continue;
    float l = half ? l_b : l_a, m = half ? m_b : m_a;
    int gr = it.row0 + r, tok = gr / G, hh = it.kvh * G + gr % G;
    size_t orow = (size_t)(r0 + tok) * ATT_QH + hh;
    if (it.part < 0) {
      float inv = l > 0.f ? 1.f / l : 0.f;
      const bf16* gate = qkv + (size_t)(r0 + tok) * RW + hh * 2 * D + D;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        int d = n * 8 + 2 * t4;
        float v0 = __bfloat162float(__float2bfloat16(o[n][half * 2] * inv));
        float v1 = __bfloat162float(__float2bfloat16(o[n][half * 2 + 1] * inv));
        float g0 = __bfloat162float(gate[d]), g1 = __bfloat162float(gate[d + 1]);
        out[orow * D + d] = __float2bfloat16(v0 / (1.f + __expf(-g0)));
        out[orow * D + d + 1] = __float2bfloat16(v1 / (1.f + __expf(-g1)));
      }
    } else {
      float* po = part_o + ((size_t)it.part * ROWS + r) * D;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        int d = n * 8 + 2 * t4;
        po[d] = o[n][half * 2];
        po[d + 1] = o[n][half * 2 + 1];
      }
      if (t4 == 0) {
        part_ml[((size_t)it.part * ROWS + r) * 2] = m;
        part_ml[((size_t)it.part * ROWS + r) * 2 + 1] = l;
      }
    }
  }
}

// ---- fp8 KV, register-converting kernel (g_attn8; 27B only). One 64-key tile = one KV page: K [64 keys][256] and V
// stored transposed by attn_prep, V^T [256 dims][64 keys], both contiguous 16 KiB per (page, kv head), so a tile is two
// straight cp.async copies into a 2-stage ring and there is no widening pass. fp8 codes become fp16 in registers
// (cvt e4m3x2 -> f16x2, exact) right before an fp16 mma.m16n8k16 (fp32 accumulate); Q is staged as fp16 x 16 (exact
// power-of-two scale, undone in the softmax scale) and P is rounded to fp16. The k index of each mma is permuted so every
// operand fragment is one 128-bit shared load:
//   QK^T, k-step i of 64-dim group G: thread t4 covers dims 64G + 16 t4 + 4i + {0,1 | 2,3} (K bytes are contiguous;
//        Q fragments follow the same dims). Key of B column g in n-block n = 2c + h: 16(g >> 1) + 4c + 2h + (g & 1).
//   PV, k-chunk c (16 keys): thread t4 covers keys 16 t4 + 4c + {0,1 | 2,3}, which is where S put them, so P is the S
//        accumulator as is and V^T row (dim) 8nb + g gives all four chunks in one load.
constexpr int KT8 = 64;
static_assert(KT8 == PAGE, "attn_fa8: one tile per page");
constexpr int SMEM8 = ROWS * ROWB + 2 * 2 * KT8 * D;  // Q fp16 (32 KiB) + 2 stages x (K, V^T) fp8 = 96 KiB

__device__ __forceinline__ void mma16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                      uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void lds128(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// 4 e4m3 codes -> two f16x2 (bytes 0,1 -> lo; 2,3 -> hi), exact
__device__ __forceinline__ void cvt4(uint32_t w, uint32_t& lo, uint32_t& hi) {
  __half2_raw a = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w & 0xFFFFu), __NV_E4M3);
  __half2_raw b = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w >> 16), __NV_E4M3);
  lo = *(uint32_t*)&a;
  hi = *(uint32_t*)&b;
}
__device__ __forceinline__ uint32_t pack_f16(float a, float b) {
  __half2 v = __floats2half2_rn(a, b);
  return *(uint32_t*)&v;
}

__global__ void __launch_bounds__(NW * 32, 1)
    attn_fa8_kernel(StepDev sd, const AttnItem* items, const bf16* __restrict__ q, const bf16* __restrict__ qkv,
                    const uint8_t* __restrict__ kc, const uint8_t* __restrict__ vc, bf16* __restrict__ out,
                    float* __restrict__ part_o, float* __restrict__ part_ml, float kscale, float vscale) {
  extern __shared__ __align__(128) uint8_t smem[];
  const AttnItem it = items[blockIdx.x];
  if (it.nrows <= 0) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int slot = sd.seq_slot[it.seq], r0 = sd.seq_row0[it.seq], ctx0 = sd.seq_ctx0[it.seq];
  const int* bt = sd.block_table + (size_t)slot * sd.max_pages;
  const uint32_t sQ = (uint32_t)__cvta_generic_to_shared(smem), sKV = sQ + ROWS * ROWB;

  // Q rows -> fp16 x 16, 16-byte chunks swizzled by (row & 7)
  for (int i = tid; i < ROWS * (D / 8); i += NW * 32) {
    int r = i / (D / 8), c = i % (D / 8);
    uint32_t w[4] = {0u, 0u, 0u, 0u};
    if (r < it.nrows) {
      int gr = it.row0 + r, tok = gr / G, hh = it.kvh * G + gr % G;
      int4 raw = *(const int4*)(q + ((size_t)(r0 + tok) * ATT_QH + hh) * D + c * 8);
      const __nv_bfloat162* b2 = (const __nv_bfloat162*)&raw;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        float2 f = __bfloat1622float2(b2[e]);
        w[e] = pack_f16(f.x * 16.f, f.y * 16.f);
      }
    }
    *(int4*)(smem + r * ROWB + ((c ^ (r & 7)) << 4)) = make_int4(w[0], w[1], w[2], w[3]);
  }
  const int ntiles = (it.kend - it.kbeg + KT8 - 1) / KT8;
  const int pg0 = it.kbeg / KT8;  // kbeg is page aligned (plan aligns splits to KT8)
  auto load = [&](int stage, int ti) {
    const size_t pb = ((size_t)bt[pg0 + ti] * ATT_KVH + it.kvh) * (size_t)(KT8 * D);
    const uint8_t* kb = kc + pb;
    const uint8_t* vb = vc + pb;
    const uint32_t sK = sKV + stage * 2 * KT8 * D, sV = sK + KT8 * D;
#pragma unroll
    for (int i = tid; i < KT8 * D / 16; i += NW * 32) {
      int kr = i >> 4, c = i & 15;
      cp16(sK + kr * D + ((c ^ ((kr & 1) << 2)) << 4), kb + i * 16);
      cp16(sV + i * 16, vb + i * 16);
    }
  };
  load(0, 0);
  cp_commit();

  const int wr = warp * 16;
  int pos_a = -1, pos_b = -1;
  if (wr + g < it.nrows) pos_a = ctx0 + (it.row0 + wr + g) / G;
  if (wr + g + 8 < it.nrows) pos_b = ctx0 + (it.row0 + wr + g + 8) / G;
  const bool warp_active = wr < it.nrows;
  float o[D / 8][4];
#pragma unroll
  for (int n = 0; n < D / 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
  // softmax scale * log2(e) * k scale, / 16 for the Q staging scale (exact)
  const float sl2 = (1.f / 16.f) * 1.44269504f * kscale * (1.f / 16.f);
  const uint32_t qrow_a = sQ + (wr + g) * ROWB, qrow_b = sQ + (wr + g + 8) * ROWB;

  for (int ti = 0; ti < ntiles; ti++) {
    if (ti + 1 < ntiles) load((ti + 1) & 1, ti + 1);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    if (warp_active) {
      const uint32_t sK = sKV + (ti & 1) * 2 * KT8 * D, sV = sK + KT8 * D;
      const int kb = it.kbeg + ti * KT8;
      float s[KT8 / 8][4];
#pragma unroll
      for (int n = 0; n < KT8 / 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
      for (int G4 = 0; G4 < D / 64; G4++) {
        uint32_t qa[4][4];
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int c = 8 * G4 + 2 * t4 + h, sw = (c ^ g) << 4;  // row & 7 == g for rows wr+g and wr+g+8
          lds128(qrow_a + sw, qa[2 * h][0], qa[2 * h][2], qa[2 * h + 1][0], qa[2 * h + 1][2]);
          lds128(qrow_b + sw, qa[2 * h][1], qa[2 * h][3], qa[2 * h + 1][1], qa[2 * h + 1][3]);
        }
#pragma unroll
        for (int n = 0; n < KT8 / 8; n++) {
          const int kr = 16 * (g >> 1) + 4 * (n >> 1) + 2 * (n & 1) + (g & 1), c = 4 * G4 + t4;
          uint32_t kw[4];
          lds128(sK + kr * D + ((c ^ ((kr & 1) << 2)) << 4), kw[0], kw[1], kw[2], kw[3]);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            uint32_t b0, b1;
            cvt4(kw[i], b0, b1);
            mma16(s[n], qa[i][0], qa[i][1], qa[i][2], qa[i][3], b0, b1);
          }
        }
      }
      // mask + online softmax; S column (n, 2 t4 + j) is key kb + 16 t4 + 4 (n >> 1) + 2 (n & 1) + j
      float mx_a = m_a, mx_b = m_b;
#pragma unroll
      for (int n = 0; n < KT8 / 8; n++) {
        const int key = kb + 16 * t4 + 4 * (n >> 1) + 2 * (n & 1);
        s[n][0] = (key > pos_a || key >= it.kend) ? -INFINITY : s[n][0] * sl2;
        s[n][1] = (key + 1 > pos_a || key + 1 >= it.kend) ? -INFINITY : s[n][1] * sl2;
        s[n][2] = (key > pos_b || key >= it.kend) ? -INFINITY : s[n][2] * sl2;
        s[n][3] = (key + 1 > pos_b || key + 1 >= it.kend) ? -INFINITY : s[n][3] * sl2;
        mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
        mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
      }
      mx_a = fmaxf(mx_a, __shfl_xor_sync(~0u, mx_a, 1));
      mx_a = fmaxf(mx_a, __shfl_xor_sync(~0u, mx_a, 2));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(~0u, mx_b, 1));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(~0u, mx_b, 2));
      const float ua = mx_a == -INFINITY ? 0.f : mx_a, ub = mx_b == -INFINITY ? 0.f : mx_b;
      const float ca = exp2f(m_a - ua), cb = exp2f(m_b - ub);
      m_a = mx_a;
      m_b = mx_b;
      float ps_a = 0.f, ps_b = 0.f;
      uint32_t pf[KT8 / 16][4];
#pragma unroll
      for (int n = 0; n < KT8 / 8; n++) {
        float p0 = exp2f(s[n][0] - ua), p1 = exp2f(s[n][1] - ua);
        float p2 = exp2f(s[n][2] - ub), p3 = exp2f(s[n][3] - ub);
        ps_a += p0 + p1;
        ps_b += p2 + p3;
        pf[n >> 1][(n & 1) * 2] = pack_f16(p0, p1);
        pf[n >> 1][(n & 1) * 2 + 1] = pack_f16(p2, p3);
      }
      l_a = l_a * ca + ps_a;
      l_b = l_b * cb + ps_b;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        o[n][0] *= ca;
        o[n][1] *= ca;
        o[n][2] *= cb;
        o[n][3] *= cb;
      }
      // O += P V: V^T row 8 nb + g, bytes 16 t4 .. +15 = keys of k-chunks 0..3
#pragma unroll
      for (int nb = 0; nb < D / 8; nb++) {
        uint32_t vw[4];
        lds128(sV + (8 * nb + g) * KT8 + t4 * 16, vw[0], vw[1], vw[2], vw[3]);
#pragma unroll
        for (int c = 0; c < KT8 / 16; c++) {
          uint32_t b0, b1;
          cvt4(vw[c], b0, b1);
          mma16(o[nb], pf[c][0], pf[c][1], pf[c][2], pf[c][3], b0, b1);
        }
      }
    }
    __syncthreads();
  }
  if (!warp_active) return;
#pragma unroll
  for (int n = 0; n < D / 8; n++) o[n][0] *= vscale, o[n][1] *= vscale, o[n][2] *= vscale, o[n][3] *= vscale;
  l_a += __shfl_xor_sync(~0u, l_a, 1);
  l_a += __shfl_xor_sync(~0u, l_a, 2);
  l_b += __shfl_xor_sync(~0u, l_b, 1);
  l_b += __shfl_xor_sync(~0u, l_b, 2);
  const int ra = wr + g, rb = wr + g + 8;
  const int RW = ATT_RW;
#pragma unroll  // static o[][half * 2] index: a runtime one put all of o in local memory (development notes S-c3)
  for (int half = 0; half < 2; half++) {
    int r = half ? rb : ra;
    if (r >= it.nrows) continue;
    float l = half ? l_b : l_a, m = half ? m_b : m_a;
    int gr = it.row0 + r, tok = gr / G, hh = it.kvh * G + gr % G;
    size_t orow = (size_t)(r0 + tok) * ATT_QH + hh;
    if (it.part < 0) {
      float inv = l > 0.f ? 1.f / l : 0.f;
      const bf16* gate = qkv + (size_t)(r0 + tok) * RW + hh * 2 * D + D;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        int d = n * 8 + 2 * t4;
        float v0 = __bfloat162float(__float2bfloat16(o[n][half * 2] * inv));
        float v1 = __bfloat162float(__float2bfloat16(o[n][half * 2 + 1] * inv));
        float g0 = __bfloat162float(gate[d]), g1 = __bfloat162float(gate[d + 1]);
        out[orow * D + d] = __float2bfloat16(v0 / (1.f + __expf(-g0)));
        out[orow * D + d + 1] = __float2bfloat16(v1 / (1.f + __expf(-g1)));
      }
    } else {
      float* po = part_o + ((size_t)it.part * ROWS + r) * D;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        int d = n * 8 + 2 * t4;
        po[d] = o[n][half * 2];
        po[d + 1] = o[n][half * 2 + 1];
      }
      if (t4 == 0) {
        part_ml[((size_t)it.part * ROWS + r) * 2] = m;
        part_ml[((size_t)it.part * ROWS + r) * 2 + 1] = l;
      }
    }
  }
}

// ---- bf16 KV, page-aware dense kernel (g_attn16; 27B with KV8=0, i.e. the exact preset). The bf16 twin of attn_fa8 in
// data movement, but with the old kernel's math kept instruction for instruction: 32-key tiles, the same ldmatrix
// fragments (dims and keys in natural order), the same mma sequence into the same accumulators, the same online-softmax
// sequence and bf16 P. For the same plan (unchanged: splits stay 32-key aligned) its output is therefore expected to be
// bit-identical to attn_fa_kernel<false> on dense items; what changes is how the tiles get to shared memory:
//  - A 32-key tile is half a KV page, so its K and its V are each one contiguous 16 KiB run: one block-table lookup per
//    tile (prefetched a tile ahead, __ldg) instead of one per 16-byte chunk, a fully unrolled cp.async loop, and no
//    dynamically indexed per-thread block arrays (local memory in the old kernel).
//  - K and V have separate 2-deep rings, so three 16 KiB half-tiles are in flight while the warps compute instead of
//    one 32 KiB tile: QK^T of tile t overlaps the V_t, K_t+1, V_t+1 copies; PV of t overlaps K_t+1, V_t+1, K_t+2. Still
//    two barriers per tile (one before QK^T, one before PV).
//  - Keys past kend are zero-filled (the old kernel read whatever the page held there; masked either way, so only a
//    non-finite stale value could ever differ, and only in the old kernel's favour of producing NaN).
//  - No QSA sparse machinery (the 27B never passes `sel`).
// V stays key-major and is read with ldmatrix.trans, so attn_prep, page copies and snapshots are untouched: attn_fa8 needs
// a transposed V page only because ldmatrix cannot transpose 8-bit data.
constexpr int SMEM16 = ROWS * ROWB + 2 * 2 * KT * ROWB;  // Q + K ring (2 x 32 keys) + V ring (2 x 32 keys) = 96 KiB
static_assert(PAGE % KT == 0, "attn_fa16: a key tile must not straddle a page");
static_assert(KT * (D / 8) % (NW * 32) == 0, "attn_fa16: tile copy loop");

__global__ void __launch_bounds__(NW * 32, 1)
    attn_fa16_kernel(StepDev sd, const AttnItem* items, const bf16* __restrict__ q, const bf16* __restrict__ qkv,
                     const bf16* __restrict__ kc, const bf16* __restrict__ vc, bf16* __restrict__ out,
                     float* __restrict__ part_o, float* __restrict__ part_ml) {
  extern __shared__ __align__(128) uint8_t smem[];
  const AttnItem it = items[blockIdx.x];
  if (it.nrows <= 0) return;  // padding entry (Attention::pad_to)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int slot = sd.seq_slot[it.seq], r0 = sd.seq_row0[it.seq], ctx0 = sd.seq_ctx0[it.seq];
  const int* bt = sd.block_table + (size_t)slot * sd.max_pages;
  const uint32_t sQ = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sKr = sQ + ROWS * ROWB, sVr = sKr + 2 * KT * ROWB;  // ring buffer b at +b * KT * ROWB

  // ---- Q tile (rows it.row0 .. +nrows), zero-fill the rest (as the old kernel)
  for (int i = tid; i < ROWS * (D / 8); i += NW * 32) {
    int r = i / (D / 8), c = i % (D / 8);
    uint32_t dst = sQ + swz(r, c);
    if (r < it.nrows) {
      int gr = it.row0 + r, tok = gr / G, hh = it.kvh * G + gr % G;
      cp16(dst, q + ((size_t)(r0 + tok) * ATT_QH + hh) * D + c * 8);
    } else {
      *(int4*)(smem + (dst - sQ)) = make_int4(0, 0, 0, 0);
    }
  }
  const int ntiles = (it.kend - it.kbeg + KT - 1) / KT;  // kbeg is a multiple of KT (plan), so no tile straddles a page
  auto page_of = [&](int ti) -> int { return ti < ntiles ? __ldg(bt + (it.kbeg + ti * KT) / PAGE) : 0; };
  // 32 keys of K or V (tile ti) into ring buffer ti & 1, keys >= kend zero-filled. Always commits one group (empty past
  // the last tile) so that the wait counts in the loop stay fixed.
  auto load_half = [&](const bf16* cache, uint32_t ring, int ti, int page) {
    if (ti < ntiles) {
      const int kb = it.kbeg + ti * KT;
      const bf16* src = cache + (((size_t)page * ATT_KVH + it.kvh) * PAGE + kb % PAGE) * D;
      const uint32_t dst = ring + (ti & 1) * KT * ROWB;
#pragma unroll
      for (int j = 0; j < KT * (D / 8) / (NW * 32); j++) {
        const int i = tid + j * NW * 32, r = i / (D / 8), c = i % (D / 8);
        cp16z(dst + swz(r, c), src + (size_t)i * 8, kb + r < it.kend);
      }
    }
    cp_commit();
  };
  // group order: {Q, K0}, V0, K1, then per tile t: V_t+1 (before QK^T of t), K_t+2 (before PV of t)
  {
    const int p0 = page_of(0);
    load_half(kc, sKr, 0, p0);
    load_half(vc, sVr, 0, p0);
  }
  int pv = page_of(1);  // page of the next V load (tile ti + 1)
  load_half(kc, sKr, 1, pv);
  int pk = page_of(2);  // page of the next K load (tile ti + 2)

  // per-lane row positions (rows g and g+8 of this warp's 16-row slice)
  const int wr = warp * 16;
  int pos_a = -1, pos_b = -1;
  {
    int ra = wr + g, rb = wr + g + 8;
    if (ra < it.nrows) pos_a = ctx0 + (it.row0 + ra) / G;
    if (rb < it.nrows) pos_b = ctx0 + (it.row0 + rb) / G;
  }
  const bool warp_active = wr < it.nrows;
  float o[D / 8][4];
#pragma unroll
  for (int n = 0; n < D / 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
  const float sl2 = (1.f / 16.f) * 1.44269504f * 1.f;  // softmax scale * log2(e), the same constant as the old kernel

  for (int ti = 0; ti < ntiles; ti++) {
    cp_wait<2>();     // this thread's Q and K_ti copies are done (V_ti, K_ti+1 may still be in flight)
    __syncthreads();  // ... everyone's; and every warp is past PV of ti-1, so V buffer (ti+1)&1 is free
    load_half(vc, sVr, ti + 1, pv);
    const int kb = it.kbeg + ti * KT;
    const uint32_t sK = sKr + (ti & 1) * KT * ROWB, sV = sVr + (ti & 1) * KT * ROWB;
    uint32_t pa[KT / 8][2];
    if (warp_active) {
      // S = Q K^T : 16 rows x 32 keys
      float s[KT / 8][4];
#pragma unroll
      for (int n = 0; n < KT / 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < D / 16; kk++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(sQ + swz(wr + (lane & 15), kk * 2 + (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
        for (int np = 0; np < KT / 16; np++) {
          uint32_t b0, b1, b2, b3;
          int key = np * 16 + (lane >> 4) * 8 + (lane & 7);
          ldsm_x4(sK + swz(key, kk * 2 + ((lane >> 3) & 1)), b0, b1, b2, b3);
          mma(s[2 * np], a0, a1, a2, a3, b0, b1);
          mma(s[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
      // mask + online softmax (masked = -inf; a row with nothing valid yet keeps m = -inf). Accumulator column 2 t4 + j
      // of n-block n is key kb + 8 n + 2 t4 + j (natural order).
      float mx_a = m_a, mx_b = m_b;
#pragma unroll
      for (int n = 0; n < KT / 8; n++) {
        const int key = kb + 8 * n + 2 * t4;
        s[n][0] = (key > pos_a || key >= it.kend) ? -INFINITY : s[n][0] * sl2;
        s[n][1] = (key + 1 > pos_a || key + 1 >= it.kend) ? -INFINITY : s[n][1] * sl2;
        s[n][2] = (key > pos_b || key >= it.kend) ? -INFINITY : s[n][2] * sl2;
        s[n][3] = (key + 1 > pos_b || key + 1 >= it.kend) ? -INFINITY : s[n][3] * sl2;
        mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
        mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
      }
      mx_a = fmaxf(mx_a, __shfl_xor_sync(~0u, mx_a, 1));
      mx_a = fmaxf(mx_a, __shfl_xor_sync(~0u, mx_a, 2));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(~0u, mx_b, 1));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(~0u, mx_b, 2));
      const float ua = mx_a == -INFINITY ? 0.f : mx_a, ub = mx_b == -INFINITY ? 0.f : mx_b;
      float ca = exp2f(m_a - ua), cb = exp2f(m_b - ub);
      m_a = mx_a;
      m_b = mx_b;
      float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
      for (int n = 0; n < KT / 8; n++) {
        float p0 = exp2f(s[n][0] - ua), p1 = exp2f(s[n][1] - ua);
        float p2 = exp2f(s[n][2] - ub), p3 = exp2f(s[n][3] - ub);
        ps_a += p0 + p1;
        ps_b += p2 + p3;
        pa[n][0] = pack_bf16(p0, p1);
        pa[n][1] = pack_bf16(p2, p3);
      }
      l_a = l_a * ca + ps_a;
      l_b = l_b * cb + ps_b;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        o[n][0] *= ca;
        o[n][1] *= ca;
        o[n][2] *= cb;
        o[n][3] *= cb;
      }
    }
    cp_wait<2>();     // this thread's V_ti copies are done (K_ti+1, V_ti+1 may still be in flight)
    __syncthreads();  // ... everyone's; and every warp is past QK^T of ti, so K buffer ti&1 is free
    load_half(kc, sKr, ti + 2, pk);
    pv = pk;
    pk = page_of(ti + 3);  // consumed one tile from now, so the lookup latency is hidden behind PV
    if (warp_active) {
      // O += P V : P as A (16 x 32 keys), V via ldmatrix.trans
#pragma unroll
      for (int kk = 0; kk < KT / 16; kk++) {
        uint32_t a0 = pa[2 * kk][0], a1 = pa[2 * kk][1], a2 = pa[2 * kk + 1][0], a3 = pa[2 * kk + 1][1];
#pragma unroll
        for (int np = 0; np < D / 16; np++) {
          uint32_t b0, b1, b2, b3;
          int key = kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
          ldsm_x4_t(sV + swz(key, np * 2 + (lane >> 4)), b0, b1, b2, b3);
          mma(o[2 * np], a0, a1, a2, a3, b0, b1);
          mma(o[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
  }
  if (!warp_active) return;
  // row sums across the quad
  l_a += __shfl_xor_sync(~0u, l_a, 1);
  l_a += __shfl_xor_sync(~0u, l_a, 2);
  l_b += __shfl_xor_sync(~0u, l_b, 1);
  l_b += __shfl_xor_sync(~0u, l_b, 2);
  const int ra = wr + g, rb = wr + g + 8;
  const int RW = ATT_RW;  // qkv row width (gate lives there)
#pragma unroll  // static o[][half * 2] index: a runtime one put all of o in local memory (development notes S-c3)
  for (int half = 0; half < 2; half++) {
    int r = half ? rb : ra;
    if (r >= it.nrows) continue;
    float l = half ? l_b : l_a, m = half ? m_b : m_a;
    int gr = it.row0 + r, tok = gr / G, hh = it.kvh * G + gr % G;
    size_t orow = (size_t)(r0 + tok) * ATT_QH + hh;
    if (it.part < 0) {
      float inv = l > 0.f ? 1.f / l : 0.f;
      const bf16* gate = qkv + (size_t)(r0 + tok) * RW + hh * 2 * D + D;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        int d = n * 8 + 2 * t4;
        float v0 = __bfloat162float(__float2bfloat16(o[n][half * 2] * inv));
        float v1 = __bfloat162float(__float2bfloat16(o[n][half * 2 + 1] * inv));
        float g0 = __bfloat162float(gate[d]), g1 = __bfloat162float(gate[d + 1]);
        out[orow * D + d] = __float2bfloat16(v0 / (1.f + __expf(-g0)));
        out[orow * D + d + 1] = __float2bfloat16(v1 / (1.f + __expf(-g1)));
      }
    } else {
      float* po = part_o + ((size_t)it.part * ROWS + r) * D;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        int d = n * 8 + 2 * t4;
        po[d] = o[n][half * 2];
        po[d + 1] = o[n][half * 2 + 1];
      }
      if (t4 == 0) {
        part_ml[((size_t)it.part * ROWS + r) * 2] = m;
        part_ml[((size_t)it.part * ROWS + r) * 2 + 1] = l;
      }
    }
  }
}

// ---- bf16 KV, fa8-shaped exact kernel (g_attn16f; ATTN16F=1, 27B with KV8=0). The old bf16 kernel (and attn_fa16) run
// one CTA of 4 warps per SM (96 KiB smem), i.e. one warp per SM sub-partition, so every ldmatrix -> mma -> softmax
// dependency stalls in full: ~7 TFLOPS, ~143 GB/s at 48-row verify tiles (development notes S-c1). This kernel keeps the precision
// class (bf16 Q/K/V, bf16 P, fp32 accumulate and softmax, same ldmatrix fragments and mma per 32 keys) and changes the
// shape:
//  - 8 warps = 4 row slices (16 rows each) x 2 key halves. A tile is one 64-key KV page; warp (rs, kh) runs the old
//    kernel's 32-key step on keys 32 kh .. +31 of every tile with its own online-softmax state, so two warps share each
//    sub-partition and hide each other's latency. The two halves are merged in shared memory at the end (exactly like
//    attn_combine merges splits), so the result differs from the old kernel only in summation order.
//  - K and V of a page are each one contiguous 32 KiB run, loaded into single K and V buffers (Q 32 + K 32 + V 32 = 96
//    KiB): V_t is in flight during QK^T of tile t, K_t+1 during PV of tile t. Two barriers per 64 keys.
//  - Splits are page aligned (plan: kt = 64). Keys past kend are zero-filled. No QSA sparse path (27B never passes sel).
constexpr int NW16F = 8, KT16F = 64;
constexpr int SMEM16F = ROWS * ROWB + 2 * KT16F * ROWB;  // 96 KiB
static_assert(KT16F == PAGE, "attn_fa16f: one tile per page");
static_assert(KT16F * (D / 8) % (NW16F * 32) == 0, "attn_fa16f: tile copy loop");
static_assert(4 * 32 * 32 * 16 <= 2 * KT16F * ROWB, "attn_fa16f: merge buffer fits in K+V");

__global__ void __launch_bounds__(NW16F * 32, 1)
    attn_fa16f_kernel(StepDev sd, const AttnItem* items, const bf16* __restrict__ q, const bf16* __restrict__ qkv,
                      const bf16* __restrict__ kc, const bf16* __restrict__ vc, bf16* __restrict__ out,
                      float* __restrict__ part_o, float* __restrict__ part_ml, int pf) {
  extern __shared__ __align__(128) uint8_t smem[];
  const AttnItem it = items[blockIdx.x];
  if (it.nrows <= 0) return;  // padding entry (Attention::pad_to)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int rs = warp & 3, kh = warp >> 2;
  const int slot = sd.seq_slot[it.seq], r0 = sd.seq_row0[it.seq], ctx0 = sd.seq_ctx0[it.seq];
  const int* bt = sd.block_table + (size_t)slot * sd.max_pages;
  const uint32_t sQ = (uint32_t)__cvta_generic_to_shared(smem);
  const uint32_t sK = sQ + ROWS * ROWB, sV = sK + KT16F * ROWB;

  // ---- Q tile (rows it.row0 .. +nrows), zero-fill the rest (as the old kernel)
  for (int i = tid; i < ROWS * (D / 8); i += NW16F * 32) {
    int r = i / (D / 8), c = i % (D / 8);
    uint32_t dst = sQ + swz(r, c);
    if (r < it.nrows) {
      int gr = it.row0 + r, tok = gr / G, hh = it.kvh * G + gr % G;
      cp16(dst, q + ((size_t)(r0 + tok) * ATT_QH + hh) * D + c * 8);
    } else {
      *(int4*)(smem + (dst - sQ)) = make_int4(0, 0, 0, 0);
    }
  }
  const int ntiles = (it.kend - it.kbeg + KT16F - 1) / KT16F;
  const int pg0 = it.kbeg / KT16F;  // kbeg is page aligned (plan aligns splits to 64 when g_attn16f)
  auto load = [&](const bf16* cache, uint32_t dst, int ti) {  // one page of K or V, keys >= kend zero-filled
    const int kb = it.kbeg + ti * KT16F;
    const bf16* src = cache + ((size_t)__ldg(bt + pg0 + ti) * ATT_KVH + it.kvh) * (size_t)(KT16F * D);
#pragma unroll
    for (int j = 0; j < KT16F * (D / 8) / (NW16F * 32); j++) {
      const int i = tid + j * NW16F * 32, r = i / (D / 8), c = i % (D / 8);
      cp16z(dst + swz(r, c), src + (size_t)i * 8, kb + r < it.kend);
    }
  };
  // L2 prefetch of the K and V pages pf tiles ahead (one 128-byte line of each per thread = 32 KiB each): smem holds only
  // one tile in flight, so this is what keeps enough bytes in flight to stream at bandwidth.
  auto prefetch = [&](int ti) {
    if (ti >= ntiles) return;
    const size_t o = ((size_t)__ldg(bt + pg0 + ti) * ATT_KVH + it.kvh) * (size_t)(KT16F * D) + (size_t)tid * 64;
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(kc + o));
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(vc + o));
  };
  for (int i = 1; i <= pf; i++) prefetch(i);
  load(kc, sK, 0);
  cp_commit();  // group {Q, K_0}
  load(vc, sV, 0);
  cp_commit();  // group {V_0}

  const int wr = rs * 16;
  int pos_a = -1, pos_b = -1;
  if (wr + g < it.nrows) pos_a = ctx0 + (it.row0 + wr + g) / G;
  if (wr + g + 8 < it.nrows) pos_b = ctx0 + (it.row0 + wr + g + 8) / G;
  const bool warp_active = wr < it.nrows;
  float o[D / 8][4];
#pragma unroll
  for (int n = 0; n < D / 8; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  float m_a = -INFINITY, m_b = -INFINITY, l_a = 0.f, l_b = 0.f;
  const float sl2 = (1.f / 16.f) * 1.44269504f * 1.f;  // softmax scale * log2(e), the same constant as the old kernel
  const int kofs = kh * 32;                            // this warp's keys within a tile

  for (int ti = 0; ti < ntiles; ti++) {
    if (ti) cp_wait<0>();  // K_ti (the only group in flight)
    else cp_wait<1>();     // {Q, K_0}; V_0 may still be in flight
    __syncthreads();       // K_ti visible; every warp is past PV of ti-1, so the V buffer is free
    if (ti) {
      load(vc, sV, ti);
      cp_commit();
    }
    if (pf) prefetch(ti + pf + 1);
    const int kb = it.kbeg + ti * KT16F + kofs;
    const bool act = warp_active && kb < it.kend;  // a half tile wholly past kend has nothing to add
    uint32_t pa[KT / 8][2];
    if (act) {
      // S = Q K^T : 16 rows x 32 keys (the old kernel's fragments, K rows offset by kofs)
      float s[KT / 8][4];
#pragma unroll
      for (int n = 0; n < KT / 8; n++) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < D / 16; kk++) {
        uint32_t a0, a1, a2, a3;
        ldsm_x4(sQ + swz(wr + (lane & 15), kk * 2 + (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
        for (int np = 0; np < KT / 16; np++) {
          uint32_t b0, b1, b2, b3;
          int key = kofs + np * 16 + (lane >> 4) * 8 + (lane & 7);
          ldsm_x4(sK + swz(key, kk * 2 + ((lane >> 3) & 1)), b0, b1, b2, b3);
          mma(s[2 * np], a0, a1, a2, a3, b0, b1);
          mma(s[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
      float mx_a = m_a, mx_b = m_b;
#pragma unroll
      for (int n = 0; n < KT / 8; n++) {
        const int key = kb + 8 * n + 2 * t4;
        s[n][0] = (key > pos_a || key >= it.kend) ? -INFINITY : s[n][0] * sl2;
        s[n][1] = (key + 1 > pos_a || key + 1 >= it.kend) ? -INFINITY : s[n][1] * sl2;
        s[n][2] = (key > pos_b || key >= it.kend) ? -INFINITY : s[n][2] * sl2;
        s[n][3] = (key + 1 > pos_b || key + 1 >= it.kend) ? -INFINITY : s[n][3] * sl2;
        mx_a = fmaxf(mx_a, fmaxf(s[n][0], s[n][1]));
        mx_b = fmaxf(mx_b, fmaxf(s[n][2], s[n][3]));
      }
      mx_a = fmaxf(mx_a, __shfl_xor_sync(~0u, mx_a, 1));
      mx_a = fmaxf(mx_a, __shfl_xor_sync(~0u, mx_a, 2));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(~0u, mx_b, 1));
      mx_b = fmaxf(mx_b, __shfl_xor_sync(~0u, mx_b, 2));
      const float ua = mx_a == -INFINITY ? 0.f : mx_a, ub = mx_b == -INFINITY ? 0.f : mx_b;
      float ca = exp2f(m_a - ua), cb = exp2f(m_b - ub);
      m_a = mx_a;
      m_b = mx_b;
      float ps_a = 0.f, ps_b = 0.f;
#pragma unroll
      for (int n = 0; n < KT / 8; n++) {
        float p0 = exp2f(s[n][0] - ua), p1 = exp2f(s[n][1] - ua);
        float p2 = exp2f(s[n][2] - ub), p3 = exp2f(s[n][3] - ub);
        ps_a += p0 + p1;
        ps_b += p2 + p3;
        pa[n][0] = pack_bf16(p0, p1);
        pa[n][1] = pack_bf16(p2, p3);
      }
      l_a = l_a * ca + ps_a;
      l_b = l_b * cb + ps_b;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        o[n][0] *= ca;
        o[n][1] *= ca;
        o[n][2] *= cb;
        o[n][3] *= cb;
      }
    }
    cp_wait<0>();     // V_ti
    __syncthreads();  // V_ti visible; every warp is past QK^T of ti, so the K buffer is free
    if (ti + 1 < ntiles) {
      load(kc, sK, ti + 1);
      cp_commit();
    }
    if (act) {
      // O += P V : P as A (16 x 32 keys), V via ldmatrix.trans
#pragma unroll
      for (int kk = 0; kk < KT / 16; kk++) {
        uint32_t a0 = pa[2 * kk][0], a1 = pa[2 * kk][1], a2 = pa[2 * kk + 1][0], a3 = pa[2 * kk + 1][1];
#pragma unroll
        for (int np = 0; np < D / 16; np++) {
          uint32_t b0, b1, b2, b3;
          int key = kofs + kk * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
          ldsm_x4_t(sV + swz(key, np * 2 + (lane >> 4)), b0, b1, b2, b3);
          mma(o[2 * np], a0, a1, a2, a3, b0, b1);
          mma(o[2 * np + 1], a0, a1, a2, a3, b2, b3);
        }
      }
    }
  }
  // ---- merge the two key halves: kh=1 warps park (o, m, l) in the free K+V / Q space, kh=0 warps fold them in
  __syncthreads();  // every warp is past its last PV (V buffer) and QK^T (Q)
  float* xo = (float*)(smem + ROWS * ROWB);  // [rs][n][lane] float4, 64 KiB
  float* xml = (float*)smem;                 // [rs][lane] float4 (m_a, m_b, l_a, l_b), 2 KiB
  if (warp_active && kh) {
#pragma unroll
    for (int n = 0; n < D / 8; n++)
      *(float4*)(xo + ((size_t)(rs * 32 + n) * 32 + lane) * 4) = make_float4(o[n][0], o[n][1], o[n][2], o[n][3]);
    *(float4*)(xml + (rs * 32 + lane) * 4) = make_float4(m_a, m_b, l_a, l_b);
  }
  __syncthreads();
  if (!warp_active || kh) return;
  {
    const float4 ml = *(const float4*)(xml + (rs * 32 + lane) * 4);
    const float Ma = fmaxf(m_a, ml.x), Mb = fmaxf(m_b, ml.y);
    const float ua = Ma == -INFINITY ? 0.f : Ma, ub = Mb == -INFINITY ? 0.f : Mb;
    const float c0a = exp2f(m_a - ua), c1a = exp2f(ml.x - ua), c0b = exp2f(m_b - ub), c1b = exp2f(ml.y - ub);
#pragma unroll
    for (int n = 0; n < D / 8; n++) {
      const float4 x = *(const float4*)(xo + ((size_t)(rs * 32 + n) * 32 + lane) * 4);
      o[n][0] = o[n][0] * c0a + x.x * c1a;
      o[n][1] = o[n][1] * c0a + x.y * c1a;
      o[n][2] = o[n][2] * c0b + x.z * c1b;
      o[n][3] = o[n][3] * c0b + x.w * c1b;
    }
    l_a = l_a * c0a + ml.z * c1a;
    l_b = l_b * c0b + ml.w * c1b;
    m_a = Ma;
    m_b = Mb;
  }
  // row sums across the quad
  l_a += __shfl_xor_sync(~0u, l_a, 1);
  l_a += __shfl_xor_sync(~0u, l_a, 2);
  l_b += __shfl_xor_sync(~0u, l_b, 1);
  l_b += __shfl_xor_sync(~0u, l_b, 2);
  const int ra = wr + g, rb = wr + g + 8;
  const int RW = ATT_RW;  // qkv row width (gate lives there)
#pragma unroll  // static indexing of o[][half * 2]: a runtime index puts all of o in local memory (stack)
  for (int half = 0; half < 2; half++) {
    int r = half ? rb : ra;
    if (r >= it.nrows) continue;
    float l = half ? l_b : l_a, m = half ? m_b : m_a;
    int gr = it.row0 + r, tok = gr / G, hh = it.kvh * G + gr % G;
    size_t orow = (size_t)(r0 + tok) * ATT_QH + hh;
    if (it.part < 0) {
      float inv = l > 0.f ? 1.f / l : 0.f;
      const bf16* gate = qkv + (size_t)(r0 + tok) * RW + hh * 2 * D + D;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        int d = n * 8 + 2 * t4;
        float v0 = __bfloat162float(__float2bfloat16(o[n][half * 2] * inv));
        float v1 = __bfloat162float(__float2bfloat16(o[n][half * 2 + 1] * inv));
        float g0 = __bfloat162float(gate[d]), g1 = __bfloat162float(gate[d + 1]);
        out[orow * D + d] = __float2bfloat16(v0 / (1.f + __expf(-g0)));
        out[orow * D + d + 1] = __float2bfloat16(v1 / (1.f + __expf(-g1)));
      }
    } else {
      float* po = part_o + ((size_t)it.part * ROWS + r) * D;
#pragma unroll
      for (int n = 0; n < D / 8; n++) {
        int d = n * 8 + 2 * t4;
        po[d] = o[n][half * 2];
        po[d + 1] = o[n][half * 2 + 1];
      }
      if (t4 == 0) {
        part_ml[((size_t)it.part * ROWS + r) * 2] = m;
        part_ml[((size_t)it.part * ROWS + r) * 2 + 1] = l;
      }
    }
  }
}

// One block (256 threads = dims) per (combine group, row).
__global__ void attn_combine_kernel(StepDev sd, const AttnComb* groups, const float* part_o, const float* part_ml,
                                    const bf16* qkv, bf16* out) {
  const AttnComb cg = groups[blockIdx.x];
  int r = blockIdx.y, d = threadIdx.x;
  if (r >= cg.nrows) return;
  float M = -INFINITY;
  for (int s = 0; s < cg.nsplit; s++) M = fmaxf(M, part_ml[((size_t)(cg.part0 + s) * ROWS + r) * 2]);
  if (M == -INFINITY) M = 0.f;
  float L = 0.f, acc = 0.f;
  for (int s = 0; s < cg.nsplit; s++) {
    size_t pi = (size_t)(cg.part0 + s) * ROWS + r;
    float w = exp2f(part_ml[pi * 2] - M);
    L += part_ml[pi * 2 + 1] * w;
    acc += part_o[pi * D + d] * w;
  }
  int r0 = sd.seq_row0[cg.seq], gr = cg.row0 + r, tok = gr / G, hh = cg.kvh * G + gr % G;
  const int RW = ATT_RW;
  float v = __bfloat162float(__float2bfloat16(L > 0.f ? acc / L : 0.f));
  float gt = __bfloat162float(qkv[(size_t)(r0 + tok) * RW + hh * 2 * D + D + d]);
  out[((size_t)(r0 + tok) * ATT_QH + hh) * D + d] = __float2bfloat16(v / (1.f + __expf(-gt)));
}
}  // namespace

#ifdef FN
int g_attn8 = 0;  // Flash-Next keeps the original kernel (QSA sparse selection, V in key-major pages)
int g_attn16 = 0;
int g_attn16f = 0, g_attn16f_pf = 0;
#else
// ATTN8 (default 1; only with KV8=1): fp8 KV through attn_fa8_kernel (V pages transposed by attn_prep). ATTN8=0 = the
// original widening kernel. Default flipped 2026-11-25 after the full 16k 1-64 + 64k curve in one server (a DGX Spark, development notes).
int g_attn8 = env_int("ATTN8", 1) && env_int("KV8", 0);
// ATTN16 (default 0 until measured; only with KV8=0, i.e. bf16 KV / the exact preset): dense items through
// attn_fa16_kernel. Same plan and V layout as the old bf16 kernel, expected bit-identical output.
int g_attn16 = env_int("ATTN16", 0) && !env_int("KV8", 0);
// ATTN16F (default 0; only with KV8=0): bf16 KV through attn_fa16f_kernel (8 warps, 64-key page tiles, in-CTA merge of
// two key halves). Same precision as the old kernel, different summation order (not bit-identical). Takes precedence over
// ATTN16. development notes "S-c3".
int g_attn16f = env_int("ATTN16F", 0) && !env_int("KV8", 0);
int g_attn16f_pf = env_int("ATTN16F_PF", 0);  // attn_fa16f: L2 prefetch distance in 64-key tiles (0 = off; 1-8 measured slower)
#endif

void Attention::init(int max_items_, int max_parts_) {
  max_items = max_items_;
  max_parts = max_parts_;
  d_items = dalloc<AttnItem>(max_items);
  d_comb = dalloc<AttnComb>(max_items);
  part_o = dalloc<float>((size_t)max_parts * ROWS * D);
  part_ml = dalloc<float>((size_t)max_parts * ROWS * 2);
  for (int i = 0; i < NSTAGE; i++) {
    CK(cudaMallocHost(&h_items_r[i], sizeof(AttnItem) * max_items));
    CK(cudaMallocHost(&h_comb_r[i], sizeof(AttnComb) * max_items));
    CK(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
  }
  CK(cudaFuncSetAttribute(attn_fa_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  CK(cudaFuncSetAttribute(attn_fa_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  CK(cudaFuncSetAttribute(attn_fa8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM8));
  CK(cudaFuncSetAttribute(attn_fa16_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM16));
  CK(cudaFuncSetAttribute(attn_fa16f_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM16F));
  if (g_attn16f) fprintf(stderr, "attention: attn_fa16f (ATTN16F=1, bf16 KV)\n");
}

// Build the work list for a step: per sequence, per kv head, per 64-row tile; split long key ranges.
void Attention::plan(const StepHost& hs, int n_sm) {
  cur = ring++ % NSTAGE;
  CK(cudaEventSynchronize(ev[cur]));  // copies from this staging slot (4 steps ago) are done
  h_items = h_items_r[cur];
  h_comb = h_comb_r[cur];
  n_items = n_comb = 0;
  int ns = (int)hs.seq_slot.size();
  // keys a CTA actually reads: the full causal range, or for QSA sparse rows ~2k per token (union over its tokens)
  auto eff_keys = [&](int kend, int ntok) -> long {
    if (kend <= sparse_from) return kend;
    return std::min<long>(kend, (long)(sparse_from + 1) * std::min(ntok, 4));
  };
  long total_keys = 0;
  for (int s = 0; s < ns; s++) {
    int T = hs.seq_row0[s + 1] - hs.seq_row0[s];
    int rows = T * G, ctx0 = hs.seq_ctx0[s];
    for (int rt = 0; rt < rows; rt += ROWS) {
      int nr = std::min(ROWS, rows - rt), kend = ctx0 + (rt + nr - 1) / G + 1;
      total_keys += eff_keys(kend, (rt + nr - 1) / G - rt / G + 1) * ATT_KVH;
    }
  }
  // aim for >= 4 CTAs per SM worth of items; split length a multiple of the key tile (min 256 keys)
  const int kt = (g_attn8 || g_attn16f) ? KT8 : KT;  // attn_fa8 / attn_fa16f tiles are whole pages: splits page aligned
  long target = 4L * n_sm;
  long split = std::max<long>(256, total_keys / target);
  int parts = 0;
  for (int s = 0; s < ns; s++) {
    int T = hs.seq_row0[s + 1] - hs.seq_row0[s];
    int rows = T * G, ctx0 = hs.seq_ctx0[s];
    for (int kvh = 0; kvh < ATT_KVH; kvh++)
      for (int rt = 0; rt < rows; rt += ROWS) {
        int nr = std::min(ROWS, rows - rt);
        int kend = ctx0 + (rt + nr - 1) / G + 1;  // last row's position + 1
        long eff = eff_keys(kend, (rt + nr - 1) / G - rt / G + 1);
        int nsplit = (int)std::min<long>(cdiv((int)std::min<long>(eff, 1L << 30), (int)split), cdiv(kend, kt));
        if (nsplit > 1 && parts + nsplit > max_parts) nsplit = 1;  // fall back to one CTA
        int len = (int)align_up((size_t)cdiv(kend, nsplit), kt);
        nsplit = cdiv(kend, len);
        for (int sp = 0; sp < nsplit; sp++) {
          if (n_items >= max_items) DIE("attention work list overflow");
          AttnItem& it = h_items[n_items++];
          it.seq = s;
          it.kvh = kvh;
          it.row0 = rt;
          it.nrows = nr;
          it.kbeg = sp * len;
          it.kend = std::min(kend, (sp + 1) * len);
          it.part = nsplit > 1 ? parts + sp : -1;
        }
        if (nsplit > 1) {
          AttnComb& c = h_comb[n_comb++];
          c.seq = s;
          c.kvh = kvh;
          c.row0 = rt;
          c.nrows = nr;
          c.part0 = parts;
          c.nsplit = nsplit;
          parts += nsplit;
        }
      }
  }
  if (pad_to > 0 && n_items) {
    int ni = std::min(max_items, (n_items + pad_to - 1) / pad_to * pad_to);
    for (; n_items < ni; n_items++) h_items[n_items] = AttnItem{0, 0, 0, 0, 0, 0, -1, 0};
    if (n_comb) {
      int nc = std::min(max_items, (n_comb + pad_to - 1) / pad_to * pad_to);
      for (; n_comb < nc; n_comb++) h_comb[n_comb] = AttnComb{0, 0, 0, 0, 0, 0, 0, 0};
    }
  }
}

void Attention::run(const StepDev& sd, const bf16* q, const bf16* qkv, const void* kc, const void* vc, bf16* out,
                    bool fp8kv, float kscale, float vscale, cudaStream_t st, const uint32_t* sel, const int* nbr,
                    int selw) {
  if (!n_items) return;
  if (fp8kv && g_attn8 && !sel)
    attn_fa8_kernel<<<n_items, NW * 32, SMEM8, st>>>(sd, d_items, q, qkv, (const uint8_t*)kc, (const uint8_t*)vc, out, part_o,
                                                    part_ml, kscale, vscale);
  else if (fp8kv)
    attn_fa_kernel<true><<<n_items, NW * 32, SMEM, st>>>(sd, d_items, q, qkv, kc, vc, out, part_o, part_ml, kscale, vscale,
                                                         sel, nbr, selw);
  else if (g_attn16f && !sel)
    attn_fa16f_kernel<<<n_items, NW16F * 32, SMEM16F, st>>>(sd, d_items, q, qkv, (const bf16*)kc, (const bf16*)vc, out,
                                                           part_o, part_ml, g_attn16f_pf);
  else if (g_attn16 && !sel)
    attn_fa16_kernel<<<n_items, NW * 32, SMEM16, st>>>(sd, d_items, q, qkv, (const bf16*)kc, (const bf16*)vc, out, part_o,
                                                      part_ml);
  else
    attn_fa_kernel<false><<<n_items, NW * 32, SMEM, st>>>(sd, d_items, q, qkv, kc, vc, out, part_o, part_ml, 1.f, 1.f,
                                                          sel, nbr, selw);
  if (n_comb) attn_combine_kernel<<<dim3(n_comb, ROWS), D, 0, st>>>(sd, d_comb, part_o, part_ml, qkv, out);
}

void Attention::upload(cudaStream_t st) {
  if (n_items) CK(cudaMemcpyAsync(d_items, h_items, sizeof(AttnItem) * n_items, cudaMemcpyHostToDevice, st));
  if (n_comb) CK(cudaMemcpyAsync(d_comb, h_comb, sizeof(AttnComb) * n_comb, cudaMemcpyHostToDevice, st));
  CK(cudaEventRecord(ev[cur], st));
}

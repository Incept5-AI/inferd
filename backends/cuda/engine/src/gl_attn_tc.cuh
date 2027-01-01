// gl_attn_tc.cuh (lane pf082s, 21 Dec 2026): Glimmer prefill attention on the tensor cores, moved verbatim out of
// gl_model.cu so tools/gl_attnbench.cu can time it on synthetic K / V. Not standalone: included inside gl_model.cu's
// anonymous namespace (and the bench's), after b2f / f2b / kvrow and gl_model.h's constants.
#pragma once
// Prefill attention on the tensor cores (FA2-style, mma.sync m16n8k16 bf16, fp32 accumulation and online softmax):
// grid (tiles, HKV), 4 warps; warp w = token r0 + w of the tile, its 16 query rows = the KV head's 16 q heads (all rows
// of a warp share one position, so masking is per warp). K / V tiles of 64 keys in shared memory (rows padded to 136
// bf16). q enters as bf16(q x log2(e) / sqrt(DH)) and the softmax runs in base 2. The output is gated as k_attn's.
// tiles: [first row, rows (1..4)] pairs, every tile inside one sequence.
// TOK tokens a block (one warp each; GL_TC_TOK = 4 / 8 / 16): the block reads each K / V tile once for TOK tokens, so
// the global layers' long-context prefill re-reads K / V TOK / 4 times less than the 4-token tiles (glimspark item 1).
// Q is staged through a 4-warp (64-row) buffer in groups of 4 warps, so shared memory stays 52,224 B for any TOK.
constexpr int TC_TOK = 4, TC_KT = 64, TC_LD = DH + 8;
// K / V tiles double-buffered with cp.async (the next tile loads while this one computes); the Q stage aliases buffer 0's
// K rows (Q is in registers before the first tile is fetched).
constexpr size_t TC_SMEM = (size_t)(4 * TC_KT) * TC_LD * 2;  // 2 x (K 64 + V 64) rows = 69,632 B
__device__ __forceinline__ void cpa16(void* sm, const void* gm) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((uint32_t)__cvta_generic_to_shared(sm)), "l"(gm));
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cpa_wait1() { asm volatile("cp.async.wait_group 1;\n" ::); }
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pk(float a, float b) { __nv_bfloat162 v = __floats2bfloat162_rn(a, b); return *(uint32_t*)&v; }
// pf082s FEX: ex2.approx.ftz straight (exp2f without fast-math wraps the same MUFU.EX2 in a range check and two FMULs
// so a result below 2^-126 comes out denormal instead of 0: identical for every argument >= -126, i.e. unless a weight
// < 1e-38 survives; expected to give the same bits in practice, checked by byte comparison before use).
__device__ __forceinline__ float ex2ftz(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
template <bool FEX>
__device__ __forceinline__ float tc_exp2(float x) { if constexpr (FEX) return ex2ftz(x); else return exp2f(x); }
template <int TOK, int KT, int ST = 2, bool FEX = false>
__device__ __forceinline__ void attn_tc_body(const float* Q, const bf16* G, const uint8_t* kc, const uint8_t* vc,
                                                 glk::KvMap km, int window, const int* tiles, const int* rpos,
                                                 const int* rseq, const int* sslot, bf16* ob) {
  extern __shared__ __align__(16) unsigned char tsm[];
  bf16* Qs = (bf16*)tsm;  // aliases buffer 0's K rows
  const int tile = blockIdx.x, kh = blockIdx.y, r0 = tiles[2 * tile], nr = tiles[2 * tile + 1];
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int sq = rseq[r0], slot = sslot[sq];
  const bool live = w < nr;
  const int row = r0 + (live ? w : nr - 1), p = rpos[row];
  const int p0 = rpos[r0], pl = rpos[r0 + nr - 1];
  const int smin = (window && km.swa_min) ? km.swa_min[slot] : 0;
  const int lo = window ? max(smin, p0 - (window - 1)) : 0, hi = pl, mylo = window ? max(smin, p - (window - 1)) : 0;
  const float qs = 1.4426950408889634f * rsqrtf((float)DH);
  uint32_t qa[8][4];
  for (int grp = 0; grp < TOK / 4; grp++) {  // Q rows of warps 4 grp .. 4 grp + 3: token, head kh * 16 + j
    for (int i = tid; i < TC_TOK * 16 * DH; i += TOK * 32) {
      const int rr = i / DH, d = i % DH, ww = grp * 4 + rr / 16, j = rr % 16;
      const int rw = r0 + min(ww, nr - 1);
      Qs[rr * TC_LD + d] = f2b(Q[((size_t)rw * H + kh * GQ + j) * DH + d] * qs);
    }
    __syncthreads();
    if ((w >> 2) == grp) {
      const uint32_t base = (uint32_t)__cvta_generic_to_shared(Qs + ((w & 3) * 16 + (lane & 15)) * TC_LD + (lane >> 4) * 8);
#pragma unroll
      for (int kk = 0; kk < 8; kk++) ldsm4(base + kk * 32, qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3]);
    }
    __syncthreads();
  }
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; j++) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;  // rows g and g + 8
  auto fetch = [&](int k0, int b) {
    bf16* kb = (bf16*)tsm + (size_t)b * 2 * KT * TC_LD;
    // pf082s: one kvrow lookup per (key, 16-byte chunk) serves both K and V (was one each); same copies, same groups
#pragma unroll 4
    for (int c = tid; c < KT * (DH / 8); c += TOK * 32) {
      const int kk = c / (DH / 8), ch = c % (DH / 8);
      const size_t off = ((kvrow(km, sq, slot, min(k0 + kk, hi)) * HKV + kh) * DH + ch * 8) * 2;
      cpa16(kb + kk * TC_LD + ch * 8, kc + off);
      cpa16(kb + KT * TC_LD + kk * TC_LD + ch * 8, vc + off);
    }
  };
  // ST-stage ring (pf082s): tiles i .. i + ST - 2 are in flight while tile i computes; one barrier per tile (it also
  // guarantees every warp is done with the slot the next fetch overwrites, the one tile i - 1 used). Data movement only.
#pragma unroll
  for (int s0 = 0; s0 < ST - 1; s0++) {
    if (lo + s0 * KT <= hi) fetch(lo + s0 * KT, s0);
    cpa_commit();
  }
  int buf = 0;
  for (int k0 = lo; k0 <= hi; k0 += KT, buf = buf + 1 == ST ? 0 : buf + 1) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(ST - 2));  // tile k0 has landed
    __syncthreads();
    if (k0 + (ST - 1) * KT <= hi) fetch(k0 + (ST - 1) * KT, buf == 0 ? ST - 1 : buf - 1);
    cpa_commit();
    const bf16* Ks = (const bf16*)tsm + (size_t)buf * 2 * KT * TC_LD;
    const bf16* Vs = Ks + KT * TC_LD;
    if (k0 > p || k0 + KT - 1 < mylo) continue;  // nothing in this tile for this warp's token (warp-uniform)
    float s[KT / 8][4];
#pragma unroll
    for (int nt = 0; nt < KT / 8; nt++) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
    for (int np = 0; np < KT / 16; np++) {  // pairs of n8 tiles (16 keys)
      const uint32_t kb = (uint32_t)__cvta_generic_to_shared(Ks + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * TC_LD + ((lane >> 3) & 1) * 8);
#pragma unroll
      for (int kk = 0; kk < 8; kk++) {
        uint32_t b0, b1, b2, b3;
        ldsm4(kb + kk * 32, b0, b1, b2, b3);
        mma16816(s[2 * np], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b0, b1);
        mma16816(s[2 * np + 1], qa[kk][0], qa[kk][1], qa[kk][2], qa[kk][3], b2, b3);
      }
    }
    float mx0 = m0, mx1 = m1;
    if (k0 + KT - 1 <= p && k0 >= mylo) {  // every key of the tile is visible to this warp's token: no mask (same bits)
#pragma unroll
      for (int nt = 0; nt < KT / 8; nt++) {
        mx0 = fmaxf(mx0, fmaxf(s[nt][0], s[nt][1]));
        mx1 = fmaxf(mx1, fmaxf(s[nt][2], s[nt][3]));
      }
    } else {
#pragma unroll
    for (int nt = 0; nt < KT / 8; nt++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int key = k0 + nt * 8 + 2 * t4 + (e & 1);
        const bool ok = key <= p && key >= mylo;
        s[nt][e] = ok ? s[nt][e] : -INFINITY;
        if (e < 2) mx0 = fmaxf(mx0, s[nt][e]); else mx1 = fmaxf(mx1, s[nt][e]);
      }
    }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
      mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, o2));
      mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, o2));
    }
    const float u0 = mx0 == -INFINITY ? 0.f : mx0, u1 = mx1 == -INFINITY ? 0.f : mx1;
    const float c0 = tc_exp2<FEX>(m0 - u0), c1 = tc_exp2<FEX>(m1 - u1);
    float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
    for (int nt = 0; nt < KT / 8; nt++) {
      s[nt][0] = tc_exp2<FEX>(s[nt][0] - u0); s[nt][1] = tc_exp2<FEX>(s[nt][1] - u0);
      s[nt][2] = tc_exp2<FEX>(s[nt][2] - u1); s[nt][3] = tc_exp2<FEX>(s[nt][3] - u1);
      sum0 += s[nt][0] + s[nt][1]; sum1 += s[nt][2] + s[nt][3];
    }
    l0 = l0 * c0 + sum0; l1 = l1 * c1 + sum1;  // per-lane partial sums (reduced across the quad at the end)
    m0 = mx0; m1 = mx1;
    if (__any_sync(~0u, c0 != 1.f || c1 != 1.f)) {  // pf082s: skip when no row's running max moved (x 1 is exact)
#pragma unroll
      for (int j = 0; j < 16; j++) { o[j][0] *= c0; o[j][1] *= c0; o[j][2] *= c1; o[j][3] *= c1; }
    }
#pragma unroll
    for (int kp = 0; kp < KT / 16; kp++) {  // 16 keys per k-step: P as the A operand straight from the S accumulators
      const uint32_t a0 = pk(s[2 * kp][0], s[2 * kp][1]), a1 = pk(s[2 * kp][2], s[2 * kp][3]);
      const uint32_t a2 = pk(s[2 * kp + 1][0], s[2 * kp + 1][1]), a3 = pk(s[2 * kp + 1][2], s[2 * kp + 1][3]);
      const uint32_t vb = (uint32_t)__cvta_generic_to_shared(Vs + (kp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * TC_LD + (lane >> 4) * 8);
#pragma unroll
      for (int dp = 0; dp < 8; dp++) {  // pairs of n8 dim tiles
        uint32_t b0, b1, b2, b3;
        ldsm4t(vb + dp * 32, b0, b1, b2, b3);
        mma16816(o[2 * dp], a0, a1, a2, a3, b0, b1);
        mma16816(o[2 * dp + 1], a0, a1, a2, a3, b2, b3);
      }
    }
  }
  if (!live) return;
#pragma unroll
  for (int o2 = 1; o2 <= 2; o2 <<= 1) { l0 += __shfl_xor_sync(~0u, l0, o2); l1 += __shfl_xor_sync(~0u, l1, o2); }
  const float i0 = 1.f / l0, i1 = 1.f / l1;
  const int h0 = kh * GQ + g, h1 = h0 + 8;
  const bf16* g0 = G + (size_t)row * NQKV + QC + 2 * KVC + h0 * DH;
  const bf16* g1 = G + (size_t)row * NQKV + QC + 2 * KVC + h1 * DH;
  bf16* y0 = ob + (size_t)row * QC + h0 * DH;
  bf16* y1 = ob + (size_t)row * QC + h1 * DH;
#pragma unroll
  for (int j = 0; j < 16; j++) {
    const int d = j * 8 + 2 * t4;
    y0[d] = f2b(o[j][0] * i0 / (1.f + __expf(-b2f(g0[d]))));
    y0[d + 1] = f2b(o[j][1] * i0 / (1.f + __expf(-b2f(g0[d + 1]))));
    y1[d] = f2b(o[j][2] * i1 / (1.f + __expf(-b2f(g1[d]))));
    y1[d + 1] = f2b(o[j][3] * i1 / (1.f + __expf(-b2f(g1[d + 1]))));
  }
}

template <int TOK, int KT = TC_KT, int ST = 2, bool FEX = false>
__global__ void __launch_bounds__(TOK * 32) k_attn_tc(const float* Q, const bf16* G, const uint8_t* kc, const uint8_t* vc,
                                                 glk::KvMap km, int window, const int* tiles, const int* rpos,
                                                 const int* rseq, const int* sslot, bf16* ob) {
  attn_tc_body<TOK, KT, ST, FEX>(Q, G, kc, vc, km, window, tiles, rpos, rseq, sslot, ob);
}
// pf082s GL_TC_MINB=2: the same body at 2 blocks an SM (the compiler caps it at 128 registers)
template <int TOK, int KT, bool FEX = false>
__global__ void __launch_bounds__(TOK * 32, 2) k_attn_tc2(const float* Q, const bf16* G, const uint8_t* kc, const uint8_t* vc,
                                                 glk::KvMap km, int window, const int* tiles, const int* rpos,
                                                 const int* rseq, const int* sslot, bf16* ob) {
  attn_tc_body<TOK, KT, 2, FEX>(Q, G, kc, vc, km, window, tiles, rpos, rseq, sslot, ob);
}


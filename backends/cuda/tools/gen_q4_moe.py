#!/usr/bin/env python3
"""One-off generator (2026-12-04): q4_moe.{h,cu} from ink_kernels.cu's exact grouped FP8 expert kernels (GEMV, 64x(8NB) and
128x128 tiles, expert sort), with the MXFP8 per-32 ue8m0 scales replaced by Qwen4-FP8's fp32 scale per 128x128 block,
applied to the fp32 partial sums (weights stay exact: no rounding of w*scale to bf16)."""
import re, sys, pathlib
src = pathlib.Path(sys.argv[1])
L = (src / "ink_kernels.cu").read_text()

def cut(a, b):
    i = L.index(a); j = L.index(b, i)
    return L[i:j]

def rep(s, old, new, n=1):
    assert s.count(old) == n, (old, s.count(old))
    return s.replace(old, new)

sortb = cut("// ---- stable counting sort of the pairs by expert for large R", "// ---------------------------------------------------------------------------------------------------------- q prep")
sorta = cut("// one block, thread = expert: stable counting sort", "// ---------------------------------------------------------------------------------------------------------- MoE GEMM")
g1 = cut("// ---------------------------------------------------------------------------------------------------------- MoE GEMM", "// ---------------------------------------------------------------------------------------------------------- MMA attention")
g2 = cut("// Prefill tile: 128 output features x 128 tokens per block", "// Grouped expert GEMV for decode-sized steps")
gv = cut("// Grouped expert GEMV for decode-sized steps", "// ---- W8 dense GEMV")
helpers_pre = "__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }\n"
ws = re.search(r"__device__ __forceinline__ float warp_sum\(.*?\n}\n", L, re.S)
ws = ws.group(0) if ws else ""

# ---- decode tile (k_moe_gemm): FP8 only, block scales on the accumulator
g1 = rep(g1, "(size_t)MG_TN * (K / (FP4 ? 16 : 32));", "(size_t)0;")
g1 = rep(g1, "const int nsc = K / (FP4 ? 16 : 32);  // scale bytes per weight row", "const int nsk = K / 128, nsc = K / 16;")
g1 = rep(g1, "const uint8_t* Sg = a.S + (size_t)e * a.s_stride + (size_t)n0 * nsc;", "const float* Sg = a.S + (size_t)e * a.s_stride + (size_t)(n0 / 128) * nsk;")
g1 = rep(g1, "  // all of this tile's scales (64 rows x nsc bytes, contiguous) into shared memory\n  for (int i = tid; i < MG_TN * nsc / 4; i += 128) ((uint32_t*)sc_p)[i] = ((const uint32_t*)Sg)[i];\n", "")
g1 = rep(g1, "        const int sx = sc_p[row * nsc + k0 / 32 + half];\n        const float sf = sx ? __int_as_float(sx << 23) : __int_as_float(0x00400000);  // 2^(s - 127)\n        dq_fp8_32", "        const float sf = 1.f;\n        dq_fp8_32")
g1 = rep(g1, "  float acc[NB][4];\n", "  float acc[NB][4], tot[NB][4];\n")
g1 = rep(g1, "for (int b = 0; b < NB; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;", "for (int b = 0; b < NB; b++) for (int j = 0; j < 4; j++) acc[b][j] = tot[b][j] = 0.f;")
g1 = rep(g1, "    __syncthreads();\n  }\n  cp_wait<0>();", "    __syncthreads();\n    if ((it & 1) || it == nk - 1) {  // end of a 128-k block: its scale, then restart the partial\n      const float bs = __ldg(Sg + (it >> 1));\n#pragma unroll\n      for (int b = 0; b < NB; b++)\n#pragma unroll\n        for (int j = 0; j < 4; j++) { tot[b][j] = fmaf(acc[b][j], bs, tot[b][j]); acc[b][j] = 0.f; }\n    }\n  }\n  cp_wait<0>();")
g1 = rep(g1, "__float2bfloat16(acc[b][j] * gsc)", "__float2bfloat16(tot[b][j] * gsc)")

# ---- 128 x 128 tile (k_moe_gemm2)
g2 = rep(g2, "(FP4 ? (size_t)M2_ST * M2_TN * 4 : (size_t)M2_TN * (K / 32));", "(FP4 ? (size_t)M2_ST * M2_TN * 4 : (size_t)0);")
g2 = rep(g2, "const int nsc = K / (FP4 ? 16 : 32);", "const int nsk = K / 128, nsc = K / 16;")
g2 = rep(g2, "const uint8_t* Sg = a.S + (size_t)e * a.s_stride + (size_t)n0 * nsc;\n  if (!FP4)\n    for (int i = tid; i < M2_TN * nsc / 4; i += 256) ((uint32_t*)sc_p)[i] = ((const uint32_t*)Sg)[i];\n",
         "const float* Sb = a.S + (size_t)e * a.s_stride + (size_t)(n0 / 128) * nsk;\n  const uint8_t* Sg = nullptr;\n")
g2 = rep(g2, "        const int xa = sc_p[ra * nsc + k0 / 32 + kk / 2], xb = sc_p[rb * nsc + k0 / 32 + kk / 2];\n        const float sa = xa ? __int_as_float(xa << 23) : __int_as_float(0x00400000);\n        const float sb = xb ? __int_as_float(xb << 23) : __int_as_float(0x00400000);\n", "")
g2 = rep(g2, "          const float sc = (j & 1) ? sb : sa;\n          af[j] = bfpair(f.x * sc, f.y * sc);", "          af[j] = bfpair(f.x, f.y);")
g2 = rep(g2, "  float acc[16][4];\n", "  float acc[16][4], tot[16][4];\n")
g2 = rep(g2, "for (int b = 0; b < 16; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;", "for (int b = 0; b < 16; b++) for (int j = 0; j < 4; j++) acc[b][j] = tot[b][j] = 0.f;")
g2 = rep(g2, "    __syncthreads();\n  }\n  cp_wait<0>();", "    __syncthreads();\n    if ((it & 1) || it == nk - 1) {\n      const float bs = __ldg(Sb + (it >> 1));\n#pragma unroll\n      for (int b = 0; b < 16; b++)\n#pragma unroll\n        for (int j = 0; j < 4; j++) { tot[b][j] = fmaf(acc[b][j], bs, tot[b][j]); acc[b][j] = 0.f; }\n    }\n  }\n  cp_wait<0>();")
g2 = rep(g2, "__float2bfloat16(acc[b][j] * gsc)", "__float2bfloat16(tot[b][j] * gsc)")

# ---- GEMV
gv = rep(gv, "const uint8_t* S = a.S + (size_t)e * a.s_stride;\n  const int nsc = FP4 ? K / 16 : K / 32;", "const float* S = a.S + (size_t)e * a.s_stride;\n  const int nsk = K / 128, nsc = K / 16;")
gv = rep(gv, "        sc[r] = e4m3f(S[row * nsc + b]);", "        sc[r] = 1.f;")
gv = rep(gv, "        const int sx = S[row * nsc + (b >> 1)];\n        sc[r] = sx ? __int_as_float(sx << 23) : __int_as_float(0x00400000);", "        sc[r] = __ldg(S + (row / 128) * nsk + (b >> 3));")

# wrappers
w = cut("void moe_sort(const int* idx, int R, int TM,", "template <int PM>\nstatic void w8_launch")

hdr = '''// Qwen4-35B-A3B-FP8 routed experts (qwen4_moe, official FP8: 128x128 block scales on the experts only), grouped over
// 256 experts with bf16 activations and fp32 accumulation ("exact": no quantization beyond the checkpoint's).
// Generated by tools/gen_q4_moe.py from ink_kernels.cu.
#pragma once
#include "common.h"

namespace q4k {
struct MoeGemm {
  const uint8_t* W = nullptr;  // [E][N][K] e4m3
  const float* S = nullptr;    // [E][N/128][K/128] fp32 (weight_scale_inv: weight = q * S)
  const float* gs = nullptr;
  size_t w_stride = 0, s_stride = 0;  // bytes, floats
  int N = 0, K = 0, fp4 = 0;
  const bf16* X = nullptr;
  int ldx = 0;
  const int* rowmap = nullptr;  // input row of sorted pair pos: rowmap[pos] / rowdiv (null: pos)
  int rowdiv = 1;
  bf16* Y = nullptr;
  const int *tiles = nullptr, *ntiles = nullptr;
  int swi = 0, dbg = 0;
};
// pairs (t, j) sorted by expert: offs[E + 1], perm[pos] = pair, inv[pair] = pos; tiles of <= TM pairs of one expert
void moe_sort(const int* idx, int R, int TM, int* offs, int* perm, int* inv, int* tiles, int* ntiles, cudaStream_t st);
void moe_gemm(const MoeGemm& a, int NB, int maxtiles, cudaStream_t st);
void moe_gemm2(const MoeGemm& a, bool swi, int maxtiles, cudaStream_t st);
void moe_gemv(const MoeGemm& a, int PM, int maxtiles, cudaStream_t st);
}  // namespace q4k
'''
cu = '''// Generated by tools/gen_q4_moe.py from ink_kernels.cu (do not edit by hand).
#include "q4_moe.h"
#include <cuda_fp4.h>
#include <cuda_fp8.h>

namespace {
constexpr int NE = 256, CAP_G = 1, CAP_U = 1;
''' + helpers_pre + "__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }\n" + ws
cu += sortb.replace("inkk::", "q4k::") + sorta + g1.replace("inkk::", "q4k::") + g2.replace("inkk::", "q4k::") + gv.replace("inkk::", "q4k::")
cu += '''}  // namespace

namespace q4k {
''' + w + "}  // namespace q4k\n"
(src / "q4_moe.h").write_text(hdr)
(src / "q4_moe.cu").write_text(cu)

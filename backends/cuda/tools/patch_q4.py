#!/usr/bin/env python3
"""2026-12-04: add Qwen4-35B-A3B-FP8 (-DFN -DQ4) to the Flash-Next sources. Run once on a fresh copy of inferd-q4/spark."""
import pathlib, sys
src = pathlib.Path(sys.argv[1]) / "engine"
def edit(f, old, new, n=1):
    p = src / f; s = p.read_text()
    assert s.count(old) == n, (f, old, s.count(old))
    p.write_text(s.replace(old, new))
S = "src/"
# ---------------- constants
edit(S+"kernels.h", "#ifdef FN  // Qwen3.8-Flash-Next (qwen4_exp)\n", '''#if defined(Q4)  // Qwen4-35B-A3B (qwen4_moe: the qwen4_exp architecture at 2048; built with -DFN -DQ4)
constexpr int HID = 2048, VOCAB = 248320, INTER = 512;
constexpr int GDN_KH = 16, GDN_VH = 32, GDN_DK = 128, GDN_DV = 128, GDN_CONV = 8192, GDN_Z = 4096;
constexpr int ATT_QH = 16, ATT_KVH = 2, ATT_D = 256, ATT_ROT = 64;
constexpr int IDX_H = 4, IDX_D = 128;
constexpr int ATT_RW = ATT_QH * 2 * ATT_D + 2 * ATT_KVH * ATT_D + (IDX_H + 1) * IDX_D;
__device__ __forceinline__ float gdn_gate(float z) { return 1.f / (1.f + __expf(-z)); }  // output_gate_type sigmoid
constexpr int AB_LD = GDN_CONV + GDN_Z + 2 * GDN_VH;
#elif defined(FN)  // Qwen3.8-Flash-Next (qwen4_exp)
''')
edit(S+"fn_kernels.h", "constexpr int HC = 4, HCW = HC * HID;  // 4 residual streams of 2560\nconstexpr int HC_LR = 320, HC_DN = 328;",
     "constexpr int HC = 4, HCW = HC * HID;  // 4 residual streams of HID\n#ifdef Q4\nconstexpr int HC_LR = 256, HC_DN = 264;\nconstexpr int NEXP = 256, TOPK = 8, MOE_I = 512, ROUTER_N = 264;\nconstexpr int PLE_H = 16, PLE_DH = 128, PLE_SHARD = 1250028, PLE_NSHARD = 128, PLE_HIST = 9, PLE_RAW = 128, PLE_ROWB = 128;\n#else\nconstexpr int HC_LR = 320, HC_DN = 328;")
edit(S+"fn_kernels.h", "constexpr int PLE_H = 16, PLE_DH = 160, PLE_SHARD = 2500012, PLE_NSHARD = 128, PLE_HIST = 9;\n",
     "constexpr int PLE_H = 16, PLE_DH = 160, PLE_SHARD = 2500012, PLE_NSHARD = 128, PLE_HIST = 9, PLE_RAW = 96, PLE_ROWB = 80;\n#endif\n")
# ---------------- kernels: router for NEXP = 128 * NV, FP8 PLE rows
f = S+"fn_kernels.cu"
edit(f, "  float v[4];\n  float mx = -INFINITY;", "  constexpr int NV = NEXP / 128;\n  float v[NV];\n  float mx = -INFINITY;")
edit(f, "for (int i = 0; i < 4; i++) v[i] = bf(lg[t + i * 128])", "for (int i = 0; i < NV; i++) v[i] = bf(lg[t + i * 128])")
edit(f, "for (int i = 0; i < 4; i++) v[i] = __expf", "for (int i = 0; i < NV; i++) v[i] = __expf")
edit(f, "for (int i = 0; i < 4; i++) v[i] /= se;", "for (int i = 0; i < NV; i++) v[i] /= se;")
edit(f, "    for (int i = 0; i < 4; i++)\n      if (v[i] > bv)", "    for (int i = 0; i < NV; i++)\n      if (v[i] > bv)")
edit(f, "__global__ void ple_dequant_kernel(const uint8_t* raw, float g, bf16* emb) {\n", '''#ifdef Q4
// FP8 PLE rows: 128 e4m3 values per head x the table's one global scale
__global__ void ple_dequant_kernel(const uint8_t* raw, float g, bf16* emb) {
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < PLE_H * PLE_DH; i += blockDim.x)
    emb[(size_t)r * HID + i] = __float2bfloat16(float(*(const __nv_fp8_e4m3*)(raw + (size_t)r * PLE_H * PLE_RAW + i)) * g);
}
#else
__global__ void ple_dequant_kernel(const uint8_t* raw, float g, bf16* emb) {
''')
p = src/f; s = p.read_text(); i = s.index("#else\n__global__ void ple_dequant_kernel"); j = s.index("\n}\n", i) + 3
p.write_text(s[:j] + "#endif\n" + s[j:])
edit(f, "ple_dequant_kernel<<<M, 160, 0, st>>>", "ple_dequant_kernel<<<M, 160, 0, st>>>")
# ---------------- model header
h = S+"fn_model.h"
edit(h, '#include "gemm.h"\n', '#include "gemm.h"\n#ifdef Q4\n#include "q4_moe.h"\n#endif\n')
edit(h, "  // PLE\n  bf16* ple_kv = nullptr;", '''#ifdef Q4
  // Qwen4-35B-A3B-FP8: dense linears are bf16 in the checkpoint; routed experts FP8 with 128x128 block scales
  bf16 *b_qkvz = nullptr, *b_out = nullptr, *b_qkv = nullptr, *b_o = nullptr, *b_shg = nullptr, *b_shd = nullptr;
  float *s13 = nullptr, *s2 = nullptr;  // [E][8][16] gate|up, [E][16][4] down
#endif
  // PLE
  bf16* ple_kv = nullptr;''')
edit(h, "  int n_layers = 48, max_rows", "#ifdef Q4\n  int n_layers = 40, max_rows")
edit(h, "max_pages = 0;\n  std::vector<FnLayer> L;", "max_pages = 0;\n#else\n  int n_layers = 48, max_rows = 0, max_logits = 0, max_slots = 0, n_pages = 0, max_pages = 0;\n#endif\n  std::vector<FnLayer> L;")
edit(h, "  void moe(FnLayer& l, int M, int ex0, int ex1, bool reduce);", "  void moe(FnLayer& l, int M, int ex0, int ex1, bool reduce);\n#ifdef Q4\n  int *q_offs = nullptr, *q_perm = nullptr, *q_inv = nullptr, *q_tiles = nullptr, *q_ntiles = nullptr;\n  bf16* q_h = nullptr;\n#endif")
# ---------------- model
m = S+"fn_model.cu"
edit(m, "void Model::load(const std::string& dir,", '''#ifdef Q4
namespace {
// One layer's MoE of Qwen4-35B-A3B-FP8 (target layers and the MTP layer): e4m3 experts as stored, fp32 block scales.
void load_experts_fp8(Loader& ld, const std::string& p, FnLayer& l) {
  const size_t w13s = (size_t)2 * MOE_I * HID, w2s = (size_t)HID * MOE_I;
  const int s13n = (2 * MOE_I / 128) * (HID / 128), s2n = (HID / 128) * (MOE_I / 128);
  l.w13 = dalloc<uint8_t>(w13s * NEXP);
  l.w2 = dalloc<uint8_t>(w2s * NEXP);
  l.s13 = dalloc<float>((size_t)s13n * NEXP);
  l.s2 = dalloc<float>((size_t)s2n * NEXP);
  std::vector<float> h13((size_t)s13n * NEXP), h2((size_t)s2n * NEXP);
  for (int e = 0; e < NEXP; e++) {
    const std::string b = p + "mlp.experts." + std::to_string(e) + ".";
    const char* nm[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int j = 0; j < 3; j++) {
      auto& w = ld.get(b + nm[j] + ".weight", "F8_E4M3");
      auto& s = ld.get(b + nm[j] + ".weight_scale_inv", "F32");
      const size_t want = j < 2 ? w13s / 2 : w2s;
      const int ns = j < 2 ? s13n / 2 : s2n;
      if (w.bytes != want || s.numel() != ns || s.shape[0] != (j < 2 ? MOE_I / 128 : HID / 128))
        DIE("%s%s: shape (want 128x128 block FP8)", b.c_str(), nm[j]);
      uint8_t* dst = j < 2 ? l.w13 + w13s * e + w13s / 2 * j : l.w2 + w2s * e;
      CK(cudaMemcpy(dst, w.data, w.bytes, cudaMemcpyHostToDevice));
      memcpy(j < 2 ? h13.data() + (size_t)s13n * e + ns * j : h2.data() + (size_t)s2n * e, s.data, s.bytes);
      ld.bytes += w.bytes + s.bytes;
      ld.T.release(w);
      ld.T.release(s);
    }
  }
  CK(cudaMemcpy(l.s13, h13.data(), h13.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(l.s2, h2.data(), h2.size() * 4, cudaMemcpyHostToDevice));
}
// the layer's bf16 linears (target layers and the MTP layer)
void load_dense_q4(Loader& ld, const std::string& p, FnLayer& l) {
  if (l.gdn) {
    const std::string a = p + "linear_attn.";
    l.b_qkvz = ld.bfcat({a + "in_proj_qkv.weight", a + "in_proj_z.weight", a + "in_proj_b.weight", a + "in_proj_a.weight"}, GDN_N);
    l.b_out = ld.bfcat({a + "out_proj.weight"}, HID);
  } else {
    const std::string a = p + "self_attn.";
    l.b_qkv = ld.bfcat({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight", a + "indexer.index_qk_proj.weight"}, ATT_RW);
    l.b_o = ld.bfcat({a + "o_proj.weight"}, HID);
    l.qn = ld.bf(a + "q_norm.weight");
    l.kn = ld.bf(a + "k_norm.weight");
    l.iqn = ld.bf(a + "indexer.q_layernorm.weight");
    l.ikn = ld.bf(a + "indexer.k_layernorm.weight");
  }
  const std::string m = p + "mlp.";
  l.router = ld.bfcat({m + "gate.weight", m + "shared_expert_gate.weight"}, ROUTER_N);
  l.b_shg = ld.bfcat({m + "shared_expert.gate_proj.weight", m + "shared_expert.up_proj.weight"}, 2 * MOE_I);
  l.b_shd = ld.bfcat({m + "shared_expert.down_proj.weight"}, HID);
}
}  // namespace
#endif

void Model::load(const std::string& dir,''')
# per layer: dense + experts
p = src/m; s = p.read_text()
i = s.index("    if (l.gdn) {\n      std::string a = p + \"linear_attn.\";")
j = s.index("    std::string pl = p + \"ple.\";", i)
body = s[i:j]
q4 = '''#ifdef Q4
    load_dense_q4(ld, p, l);
    load_experts_fp8(ld, p, l);
    if (l.gdn) {
      std::string a = p + "linear_attn.";
      l.convw = ld.bf(a + "conv1d.weight");
      auto& as = T.get(a + "A_log");
      std::vector<float> v(as.numel());
      for (size_t j = 0; j < v.size(); j++) v[j] = -expf(bf2f(((const uint16_t*)as.data)[j]));
      l.negA = dalloc<float>(v.size());
      CK(cudaMemcpy(l.negA, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
      l.dtb = ld.f32(a + "dt_bias");
      l.gnorm = ld.bf(a + "norm.weight");
      n_gdn++;
    } else {
      n_att++;
    }
#else
'''
p.write_text(s[:i] + q4 + body + "#endif\n" + s[j:])
# PLE tensors
edit(m, "      ple_g = ld.scalar(e + \"ngram_embedding.weight_scale_2\");\n", '''#ifdef Q4
      ple_g = ld.scalar(e + "ngram_embedding.weight_scale");
      for (int s = 0; s < PLE_NSHARD; s++) {
        auto& w = T.get(e + "ngram_embedding.shard_" + std::to_string(s) + ".weight");
        if (w.dtype != "F8_E4M3" || w.shape[0] != PLE_SHARD || w.shape[1] != PLE_ROWB) DIE("ple shard %d shape", s);
        ple_w[s] = w.data;
        ple_s[s] = w.data;  // (no per-row scales)
      }
#else
      ple_g = ld.scalar(e + "ngram_embedding.weight_scale_2");
''')
edit(m, "        ple_s[s] = sc.data;\n      }\n", "        ple_s[s] = sc.data;\n      }\n#endif\n")
# MTP loader
p = src/m; s = p.read_text()
i = s.index("    mtp.bf = env_int(\"MTP_BF16\", 0);")
j = s.index("    fprintf(stderr, \"  MTP head loaded (expert input", i)
p.write_text(s[:i] + '''#ifdef Q4
    l.gdn = false;
    load_dense_q4(ld, p, l);
    load_experts_fp8(ld, p, l);
#else
''' + s[i:j] + "#endif\n" + s[j:])
edit(m, "(has_mtp && env_int(\"MTP_LM8\", 1)) || lm8_all", "(has_mtp && env_int(\"MTP_LM8\", MTP_LM8_DEF)) || lm8_all")
edit(m, "static float g_gin13_med = 1.f,", "#ifdef Q4\nconstexpr int MTP_LM8_DEF = 0;  // exact: drafts through the bf16 lm_head\n#else\nconstexpr int MTP_LM8_DEF = 1;\n#endif\nstatic float g_gin13_med = 1.f,")
# PLE staging sizes
edit(m, "CK(cudaMallocHost(&h_ple_raw[i], (size_t)R * PLE_H * 96));", "CK(cudaMallocHost(&h_ple_raw[i], (size_t)R * PLE_H * PLE_RAW));")
edit(m, "d_ple_raw = dalloc<uint8_t>((size_t)R * PLE_H * 96);", "d_ple_raw = dalloc<uint8_t>((size_t)R * PLE_H * PLE_RAW);")
edit(m, "CK(cudaMemcpyAsync(d_ple_raw, h_ple_raw[si], (size_t)M * PLE_H * 96,", "CK(cudaMemcpyAsync(d_ple_raw, h_ple_raw[si], (size_t)M * PLE_H * PLE_RAW,")
edit(m, "        uint8_t* o = raw + j * 96;\n        memcpy(o, ple_w[shard] + (size_t)row * 80, 80);\n        memcpy(o + 80, ple_s[shard] + (size_t)row * 10, 10);\n",
 "#ifdef Q4\n        memcpy(raw + j * PLE_RAW, ple_w[shard] + (size_t)row * PLE_ROWB, PLE_ROWB);\n#else\n        uint8_t* o = raw + j * 96;\n        memcpy(o, ple_w[shard] + (size_t)row * 80, 80);\n        memcpy(o + 80, ple_s[shard] + (size_t)row * 10, 10);\n#endif\n")
edit(m, "        const volatile uint8_t* w = ple_w[shard] + (size_t)row * 80;\n        const volatile uint8_t* s = ple_s[shard] + (size_t)row * 10;\n        acc += w[0] + w[79] + s[0] + s[9];\n",
 "#ifdef Q4\n        const volatile uint8_t* w = ple_w[shard] + (size_t)row * PLE_ROWB;\n        acc += w[0] + w[PLE_ROWB - 1];\n#else\n        const volatile uint8_t* w = ple_w[shard] + (size_t)row * 80;\n        const volatile uint8_t* s = ple_s[shard] + (size_t)row * 10;\n        acc += w[0] + w[79] + s[0] + s[9];\n#endif\n")
edit(m, "double r = ple_warm(ple_w, ple_s, (size_t)PLE_SHARD * 80, (size_t)PLE_SHARD * 10, PLE_NSHARD);",
     "#ifdef Q4\n    double r = ple_warm(ple_w, ple_s, (size_t)PLE_SHARD * PLE_ROWB, 0, PLE_NSHARD);\n#else\n    double r = ple_warm(ple_w, ple_s, (size_t)PLE_SHARD * 80, (size_t)PLE_SHARD * 10, PLE_NSHARD);\n#endif")
# scratch
edit(m, "  iqb = dalloc<bf16>((size_t)R * IDX_H * IDX_D);", '''#ifdef Q4
  q_offs = dalloc<int>(NEXP + 1);
  q_perm = dalloc<int>(RK);
  q_inv = dalloc<int>(RK);
  q_tiles = dalloc<int>(3 * (size_t)(RK + NEXP));
  q_ntiles = dalloc<int>(1);
  q_h = dalloc<bf16>((size_t)RK * MOE_I);
#endif
  iqb = dalloc<bf16>((size_t)R * IDX_H * IDX_D);''')
# hc_pre: no MX8 quant
edit(m, "  k_hc_mix(nrm, upb, dn, M, mixed, a8.q, a8.sf, inject ? inj : nullptr, st);",
     "#ifdef Q4\n  k_hc_mix(nrm, upb, dn, M, mixed, nullptr, nullptr, inject ? inj : nullptr, st);\n#else\n  k_hc_mix(nrm, upb, dn, M, mixed, a8.q, a8.sf, inject ? inj : nullptr, st);\n#endif")
# attention
edit(m, "                       int kvi, bool sparse) {\n" if False else "  gemm_mx8(a8, l.qkv, big, M, st);\n",
     "#ifdef Q4\n  gemm_bf(mixed, l.b_qkv, big, M, ATT_RW, HID, st);\n#else\n  gemm_mx8(a8, l.qkv, big, M, st);\n#endif\n")
edit(m, "  k_quant_mx8(mix, ATT_QH * ATT_D, M, ATT_QH * ATT_D, a8b.q, a8b.sf, st);\n  gemm_mx8(a8b, l.o, bo, M, st);\n",
     "#ifdef Q4\n  gemm_bf(mix, l.b_o, bo, M, HID, ATT_QH * ATT_D, st);\n#else\n  k_quant_mx8(mix, ATT_QH * ATT_D, M, ATT_QH * ATT_D, a8b.q, a8b.sf, st);\n  gemm_mx8(a8b, l.o, bo, M, st);\n#endif\n")
# GDN
edit(m, "      gemm_mx8(a8, l.qkvz, big, M, st);  // [M, 16480] = qkv | z | b | a\n",
     "#ifdef Q4\n      gemm_bf(mixed, l.b_qkvz, big, M, GDN_N, HID, st);\n#else\n      gemm_mx8(a8, l.qkvz, big, M, st);  // [M, 16480] = qkv | z | b | a\n#endif\n")
edit(m, "      k_quant_mx8(mix, GDN_Z, M, GDN_Z, a8b.q, a8b.sf, st);\n      gemm_mx8(a8b, l.out, bo, M, st);\n",
     "#ifdef Q4\n      gemm_bf(mix, l.b_out, bo, M, HID, GDN_Z, st);\n#else\n      k_quant_mx8(mix, GDN_Z, M, GDN_Z, a8b.q, a8b.sf, st);\n      gemm_mx8(a8b, l.out, bo, M, st);\n#endif\n")
# MoE
p = src/m; s = p.read_text()
i = s.index("  k_moe_offsets(m_cnt, m_offs, m_sfo13, m_sfo2, m_cur, st);\n  k_moe_gather(")
j = s.index("  if (reduce && ep > 1) {", i)
q4 = '''#ifdef Q4
  {
    // routed experts (all 256 here: ex0 = 0, ex1 = NEXP): pairs sorted by expert, one grouped GEMM per linear. Tile shape
    // by the step's size: GEMVs for decode-sized steps, 64 x 8NB tiles, 128 x 128 tiles when experts get many rows.
    if (ex0 != 0 || ex1 != NEXP) DIE("Q4: expert parallel not supported");
    const int R = M * TOPK, avg = R / NEXP;
    static const int gv_max = env_int("Q4_GEMV_MAX", 24), big_min = env_int("Q4_MOE_BIG", 32);
    const bool gv = M <= gv_max;
    const int PM = M <= 1 ? 1 : M <= 4 ? 2 : M <= 16 ? 4 : 8;
    const bool bigt = !gv && avg >= big_min;
    const int NB = avg <= 8 ? 1 : avg <= 16 ? 2 : avg <= 32 ? 4 : 8, TM = gv ? PM : bigt ? 128 : 8 * NB;
    const int maxtiles = R / TM + std::min(R, NEXP);
    q4k::moe_sort(m_ids, R, TM, q_offs, q_perm, q_inv, q_tiles, q_ntiles, st);
    auto run = [&](q4k::MoeGemm& a) {
      a.tiles = q_tiles;
      a.ntiles = q_ntiles;
      if (bigt) q4k::moe_gemm2(a, false, maxtiles, st);
      else if (gv) q4k::moe_gemv(a, PM, maxtiles, st);
      else q4k::moe_gemm(a, NB, maxtiles, st);
    };
    q4k::MoeGemm a;
    a.W = l.w13, a.S = l.s13, a.w_stride = (size_t)2 * MOE_I * HID, a.s_stride = (2 * MOE_I / 128) * (HID / 128);
    a.N = 2 * MOE_I, a.K = HID, a.X = mixed, a.ldx = HID, a.rowmap = q_perm, a.rowdiv = TOPK, a.Y = m_g1;
    run(a);
    k_silu_mul_bf16(m_g1, m_g1 + MOE_I, 2 * MOE_I, R, MOE_I, q_h, st);
    q4k::MoeGemm b;
    b.W = l.w2, b.S = l.s2, b.w_stride = (size_t)HID * MOE_I, b.s_stride = (HID / 128) * (MOE_I / 128);
    b.N = HID, b.K = MOE_I, b.X = q_h, b.ldx = MOE_I, b.rowmap = nullptr, b.rowdiv = 1, b.Y = m_y;
    run(b);
  }
  gemm_bf(mixed, l.b_shg, big, M, 2 * MOE_I, HID, st);
  k_silu_mul_bf16(big, big + MOE_I, 2 * MOE_I, M, MOE_I, shs, st);
  gemm_bf(shs, l.b_shd, m_s, M, HID, MOE_I, st);
  k_moe_combine(m_y, q_inv, m_w, m_s, m_sg, m_ids, 0, NEXP, M, bo, st);
#else
'''
p.write_text(s[:i] + q4 + s[i:j] + "#endif\n" + s[j:])
# ---------------- build
b = "build.sh"
edit(b, "    fn_check) OS=\"\";", '''    q4_*) mkdir -p build/q4obj  # Qwen4-35B-A3B-FP8 (-DFN -DQ4): q4_check q4_inferd
          q4o() { local o=build/q4obj/$(basename ${1%.*}).o
            if [ ! -f $o ] || [ $1 -nt $o ] || [ -n "$(find src -name '*.h' -newer $o -o -name '*.cuh' -newer $o | head -1)" ]; then echo "nvcc -DFN -DQ4 $1" >&2; nvcc $NVFLAGS -DFN -DQ4 -I$NCCL/include -c $1 -o $o; fi
            echo $o; }
          case $t in q4_check) T=tools/check.cu ;; *) T=tools/server.cu ;; esac
          OS=""; for f in $FNSRC src/q4_moe.cu src/sampler.cu $T; do OS="$OS $(q4o $f)"; done
          nvcc $NVFLAGS $GEMM $OS $(vck) -o build/$t -lcuda -lpthread $FNLINK ;;
    fn_check) OS="";''')

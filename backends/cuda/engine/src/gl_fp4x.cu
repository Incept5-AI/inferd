// Glimmer fast-prefill NVFP4 GEMMs (lane pf082s, 21 Dec 2026): CUTLASS sm120 block-scaled W4A4 with
//  - a per-row activation scale in the epilogue (D = bf16(alpha_w * acc * rs[m])), for activations quantised with one
//    global scale per row (2688 / row amax, the QAD recipe's per-token scale) by the fused producers in gl_model.cu;
//  - tile / schedule variants of the scalar-alpha GEMM for the tuning sweep (cfg 0 = gemm.cu's T128 auto schedule).
// Only GL_FP4_PREFILL >= 5 (opt-in, `fast` class, D10-gated) calls the per-row path; exact never comes here.
#include "gl_fp4x.h"

#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

namespace {
using namespace cutlass::epilogue::fusion;
using RS = cutlass::FloatRoundStyle;

template <class TileShape, class Sched, bool RowScale, int STAGES = 0>
struct GlFp4 {
  using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
  using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
  using ElementD = cutlass::bfloat16_t;
  // D = bf16((alpha * acc) * rs[m])
  using Alpha = Sm90ScalarBroadcast<float>;
  using Rows = Sm90ColBroadcast<0, TileShape, float, float, Stride<_1, _0, int64_t>>;
  using C0 = Sm90Compute<cutlass::multiplies, float, float, RS::round_to_nearest>;
  using EVT0 = Sm90EVT<C0, Alpha, Sm90AccFetch>;
  using C1 = Sm90Compute<cutlass::multiplies, ElementD, float, RS::round_to_nearest>;
  using EVTR = Sm90EVT<C1, Rows, EVT0>;
  using Fusion = cute::conditional_t<RowScale, EVTR, LinearCombination<ElementD, float, void, float>>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, TileShape, Shape<_1, _1, _1>,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, cutlass::layout::RowMajor, 8, ElementD,
      cutlass::layout::RowMajor, 8, cutlass::epilogue::collective::EpilogueScheduleAuto, Fusion>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, cutlass::layout::RowMajor, 32,
      ElementB, cutlass::layout::ColumnMajor, 32, float, TileShape, Shape<_1, _1, _1>,
      cute::conditional_t<STAGES == 0,
                          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
                          cutlass::gemm::collective::StageCount<(STAGES > 0 ? STAGES : 1)>>,
      Sched>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using Cfg = typename Main::Sm1xxBlkScaledConfig;

  static void run(const uint8_t* A, const uint8_t* SFA, const float* rs, const uint8_t* B, const uint8_t* SFB, bf16* D,
                  int M, int N, int K, float alpha, void* ws, size_t ws_bytes, cudaStream_t st) {
    auto sA = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {M, K, 1});
    auto sB = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {N, K, 1});
    auto sD = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {M, N, 1});
    auto lSFA = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
    auto lSFB = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
    typename Gemm::Arguments args;
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = {M, N, K, 1};
    args.mainloop = {(typename ElementA::DataType*)A, sA, (typename ElementB::DataType*)B, sB,
                     (typename ElementA::ScaleFactorType*)SFA, lSFA, (typename ElementB::ScaleFactorType*)SFB, lSFB};
    if constexpr (RowScale) {
      typename EVT0::Arguments e0{{{alpha}, {nullptr}, {}}, {}, {}};
      args.epilogue.thread = {{(float*)rs, 0.f, {}}, e0, {}};
    } else {
      args.epilogue.thread.alpha = alpha;
      args.epilogue.thread.beta = 0.f;
    }
    args.epilogue.ptr_C = nullptr;
    args.epilogue.dC = {};
    args.epilogue.ptr_D = (ElementD*)D;
    args.epilogue.dD = sD;
    Gemm g;
    if (g.can_implement(args) != cutlass::Status::kSuccess) DIE("gl fp4x can_implement M=%d N=%d K=%d", M, N, K);
    const size_t need = Gemm::get_workspace_size(args);
    if (need > ws_bytes) DIE("gl fp4x workspace %zu > %zu", need, ws_bytes);
    if (g.initialize(args, ws, st) != cutlass::Status::kSuccess) DIE("gl fp4x init");
    if (g.run(st) != cutlass::Status::kSuccess) DIE("gl fp4x run");
  }
};

using T128 = Shape<_128, _128, _128>;
using T128K256 = Shape<_128, _128, _256>;
using T256 = Shape<_256, _128, _128>;
using Auto = cutlass::gemm::collective::KernelScheduleAuto;
using Coop = cutlass::gemm::KernelTmaWarpSpecializedNvf4Sm120;
using Ping = cutlass::gemm::KernelTmaWarpSpecializedPingpongNvf4Sm120;

void* g_ws = nullptr;
size_t g_ws_bytes = 0;
void ws_need() {
  if (!g_ws) { g_ws_bytes = 64u << 20; g_ws = dalloc<uint8_t>(g_ws_bytes); }
}

template <bool R>
void dispatch(int cfg, const uint8_t* A, const uint8_t* SFA, const float* rs, const Fp4W& w, bf16* D, int M, float alpha,
              cudaStream_t st) {
  ws_need();
  switch (cfg) {
    case 0: GlFp4<T128, Auto, R>::run(A, SFA, rs, w.q, w.sf, D, M, w.N, w.K, alpha, g_ws, g_ws_bytes, st); break;
    case 1: GlFp4<T128K256, Auto, R>::run(A, SFA, rs, w.q, w.sf, D, M, w.N, w.K, alpha, g_ws, g_ws_bytes, st); break;
    case 2: GlFp4<T128, Ping, R>::run(A, SFA, rs, w.q, w.sf, D, M, w.N, w.K, alpha, g_ws, g_ws_bytes, st); break;
    case 4: GlFp4<T128, Auto, R, 2>::run(A, SFA, rs, w.q, w.sf, D, M, w.N, w.K, alpha, g_ws, g_ws_bytes, st); break;
    case 5: GlFp4<T128, Auto, R, 3>::run(A, SFA, rs, w.q, w.sf, D, M, w.N, w.K, alpha, g_ws, g_ws_bytes, st); break;
    case 6: GlFp4<T128, Ping, R, 2>::run(A, SFA, rs, w.q, w.sf, D, M, w.N, w.K, alpha, g_ws, g_ws_bytes, st); break;
#ifdef GL_FP4X_T256
    case 3: GlFp4<T256, Coop, R>::run(A, SFA, rs, w.q, w.sf, D, M, w.N, w.K, alpha, g_ws, g_ws_bytes, st); break;
#endif
    default: DIE("gl fp4x: no tile config %d", cfg);
  }
}
}  // namespace

int gl_fp4x_cfg() {
  static const int v = env_int("GL_FP4_CFG", 0);
  return v;
}
void gl_gemm_fp4_rows(const uint8_t* A, const uint8_t* SFA, const float* rs, const Fp4W& w, bf16* D, int M,
                      cudaStream_t st, int cfg) {
  dispatch<true>(cfg < 0 ? gl_fp4x_cfg() : cfg, A, SFA, rs, w, D, M, w.alpha_w, st);
}
int gl_fp4x_stages(int cfg, bool rows) {
  switch (cfg) {
    case 0: return rows ? GlFp4<T128, Auto, true>::Main::DispatchPolicy::Stages : GlFp4<T128, Auto, false>::Main::DispatchPolicy::Stages;
    default: return -1;
  }
}
void gl_gemm_fp4_cfg(const Fp4Act& a, const Fp4W& w, bf16* D, int M, cudaStream_t st, int cfg) {
  dispatch<false>(cfg < 0 ? gl_fp4x_cfg() : cfg, a.q, a.sf, nullptr, w, D, M, w.alpha_w / a.gin, st);
}

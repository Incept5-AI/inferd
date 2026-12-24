// CUTLASS GEMMs for GB10 (sm_121a): NVFP4 W4A4 (block-scaled) and FP8 W8A8 (per-token x per-channel scales).
// D[M,N] (bf16, row-major) = act[M,K] x W[N,K]^T, optionally + C (residual, may alias D).
#include "gemm.h"

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"

using namespace cute;

namespace {

// ------------------------------------------------------------------------------------------------ NVFP4
template <class TileShape, class ElementC>
struct Fp4Gemm {
  using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
  using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
  using ElementD = cutlass::bfloat16_t;
  static constexpr int AlignC = 128 / cutlass::sizeof_bits<cute::conditional_t<cute::is_void_v<ElementC>, ElementD, ElementC>>::value;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, TileShape, Shape<_1, _1, _1>,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, ElementC, cutlass::layout::RowMajor, AlignC,
      ElementD, cutlass::layout::RowMajor, 8, cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, cutlass::layout::RowMajor, 32,
      ElementB, cutlass::layout::ColumnMajor, 32, float, TileShape, Shape<_1, _1, _1>,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using Cfg = typename Main::Sm1xxBlkScaledConfig;

  static void run(const uint8_t* A, const uint8_t* SFA, const uint8_t* B, const uint8_t* SFB, bf16* D,
                  const bf16* C, int M, int N, int K, float alpha, void* ws, size_t ws_bytes, cudaStream_t st) {
    auto sA = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {M, K, 1});
    auto sB = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {N, K, 1});
    auto sC = cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, {M, N, 1});
    auto sD = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {M, N, 1});
    auto lSFA = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
    auto lSFB = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K, 1},
        {(typename ElementA::DataType*)A, sA, (typename ElementB::DataType*)B, sB,
         (typename ElementA::ScaleFactorType*)SFA, lSFA, (typename ElementB::ScaleFactorType*)SFB, lSFB},
        {{alpha, C ? 1.f : 0.f}, (cute::conditional_t<cute::is_void_v<ElementC>, void, ElementC>*)C, sC,
         (ElementD*)D, sD}};
    Gemm g;
    auto s = g.can_implement(args);
    if (s != cutlass::Status::kSuccess) DIE("fp4 gemm can_implement M=%d N=%d K=%d", M, N, K);
    size_t need = Gemm::get_workspace_size(args);
    if (need > ws_bytes) DIE("fp4 gemm workspace %zu > %zu", need, ws_bytes);
    s = g.initialize(args, ws, st);
    if (s != cutlass::Status::kSuccess) DIE("fp4 gemm init");
    s = g.run(st);
    if (s != cutlass::Status::kSuccess) DIE("fp4 gemm run");
  }
};

// ------------------------------------------------------------------------------------------------ FP8
// D = sa[m] * (sw[n] * acc) (+ C)
template <class TileShape, bool Residual>
struct Fp8Gemm {
  using E = cutlass::float_e4m3_t;
  using ElementD = cutlass::bfloat16_t;
  using ElementC = cute::conditional_t<Residual, cutlass::bfloat16_t, void>;
  using RS = cutlass::FloatRoundStyle;
  using namespace_fusion = void;
  using ScaleA = cutlass::epilogue::fusion::Sm90ColBroadcast<0, TileShape, float, float, Stride<_1, _0, int64_t>>;
  using ScaleB = cutlass::epilogue::fusion::Sm90RowBroadcast<0, TileShape, float, float, Stride<_0, _1, int64_t>>;
  using C0 = cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, float, float, RS::round_to_nearest>;
  using EVT0 = cutlass::epilogue::fusion::Sm90EVT<C0, ScaleB, cutlass::epilogue::fusion::Sm90AccFetch>;
  using C1 = cute::conditional_t<
      Residual,
      cutlass::epilogue::fusion::Sm90Compute<cutlass::homogeneous_multiply_add, ElementD, float, RS::round_to_nearest>,
      cutlass::epilogue::fusion::Sm90Compute<cutlass::multiplies, ElementD, float, RS::round_to_nearest>>;
  using EVT = cute::conditional_t<
      Residual, cutlass::epilogue::fusion::Sm90EVT<C1, ScaleA, EVT0, cutlass::epilogue::fusion::Sm90SrcFetch<ElementD>>,
      cutlass::epilogue::fusion::Sm90EVT<C1, ScaleA, EVT0>>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, TileShape, Shape<_1, _1, _1>,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, ElementC, cutlass::layout::RowMajor, 8, ElementD,
      cutlass::layout::RowMajor, 8, cutlass::epilogue::collective::EpilogueScheduleAuto, EVT>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp, E, cutlass::layout::RowMajor, 16, E,
      cutlass::layout::ColumnMajor, 16, float, TileShape, Shape<_1, _1, _1>,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

  static void run(const fp8* A, const float* sa, const fp8* B, const float* sw, bf16* D, const bf16* C, int M, int N,
                  int K, void* ws, size_t ws_bytes, cudaStream_t st) {
    auto sA = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {M, K, 1});
    auto sB = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {N, K, 1});
    auto sC = cutlass::make_cute_packed_stride(typename Kernel::StrideC{}, {M, N, 1});
    auto sD = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {M, N, 1});
    typename Gemm::Arguments args;
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = {M, N, K, 1};
    args.mainloop = {(E*)A, sA, (E*)B, sB};
    typename EVT0::Arguments e0{{(float*)sw, 0.f, {}}, {}, {}};
    if constexpr (Residual)
      args.epilogue.thread = {{(float*)sa, 0.f, {}}, e0, {}, {}};
    else
      args.epilogue.thread = {{(float*)sa, 0.f, {}}, e0, {}};
    args.epilogue.ptr_C = (cute::conditional_t<Residual, ElementD, void>*)C;
    args.epilogue.dC = sC;
    args.epilogue.ptr_D = (ElementD*)D;
    args.epilogue.dD = sD;
    Gemm g;
    auto s = g.can_implement(args);
    if (s != cutlass::Status::kSuccess) DIE("fp8 gemm can_implement M=%d N=%d K=%d", M, N, K);
    size_t need = Gemm::get_workspace_size(args);
    if (need > ws_bytes) DIE("fp8 gemm workspace %zu > %zu", need, ws_bytes);
    s = g.initialize(args, ws, st);
    if (s != cutlass::Status::kSuccess) DIE("fp8 gemm init");
    s = g.run(st);
    if (s != cutlass::Status::kSuccess) DIE("fp8 gemm run");
  }
};

// ------------------------------------------------------------------------------------------------ BF16 (Sm80 path)
using Bf16Gemm = cutlass::gemm::device::Gemm<cutlass::bfloat16_t, cutlass::layout::RowMajor, cutlass::bfloat16_t,
                                             cutlass::layout::ColumnMajor, cutlass::bfloat16_t,
                                             cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp,
                                             cutlass::arch::Sm80, cutlass::gemm::GemmShape<128, 128, 32>,
                                             cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>>;

using Bf16GemmF = cutlass::gemm::device::Gemm<cutlass::bfloat16_t, cutlass::layout::RowMajor, cutlass::bfloat16_t,
                                              cutlass::layout::ColumnMajor, float, cutlass::layout::RowMajor, float,
                                              cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                                              cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
                                              cutlass::gemm::GemmShape<16, 8, 16>>;

// 2026-11-30: the same two GEMMs with an 8-wide threadblock swizzle (tile order only: same tiles, same bits). With the
// identity order a wave walks all M tiles of one N column, so an A matrix larger than L2 (Inkling prefill chunks of 4,096+
// rows) is re-read from DRAM for every N column: 8,192-row projections ran at ~27 TFLOPS vs ~70 at 2,048. Opt-in: GEMM_SWZ=1
// (default 0 = the identity order every release so far has used).
template <class Out>
using Bf16GemmSwz = cutlass::gemm::device::Gemm<
    cutlass::bfloat16_t, cutlass::layout::RowMajor, cutlass::bfloat16_t, cutlass::layout::ColumnMajor, Out,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
    typename cutlass::gemm::device::DefaultGemmConfiguration<cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                                                             cutlass::bfloat16_t, cutlass::bfloat16_t, Out,
                                                             float>::EpilogueOutputOp,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
    cutlass::gemm::device::DefaultGemmConfiguration<cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
                                                    cutlass::bfloat16_t, cutlass::bfloat16_t, Out, float>::kStages>;
// GEMM_SWZ_MIN=<rows> (pf082s, 22 Dec): the swizzled order only for M >= rows (same bits either way; the identity order is
// ~1% faster at 2,048 rows where A fits in L2, the swizzle +5-45% at 4,096-16,384: IDEAS #166). GEMM_SWZ=1 = every M.
static bool gemm_swz(int M) {
  static const int v = [] { const char* e = getenv("GEMM_SWZ"); return e ? atoi(e) : 0; }();
  static const int mn = [] { const char* e = getenv("GEMM_SWZ_MIN"); return e ? atoi(e) : 0; }();
  return v != 0 || (mn > 0 && M >= mn);
}

using T128 = Shape<_128, _128, _128>;

}  // namespace

static void* g_ws = nullptr;
static size_t g_ws_bytes = 0;
void launch_check(const char* where) {
  static const bool on = [] { const char* e = getenv("INK_CHECK_LAUNCH"); return e && atoi(e) != 0; }();
  if (!on) return;
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) DIE("kernel launch error pending at %s: %s", where, cudaGetErrorString(e));
}
void gemm_init(size_t ws_bytes) {
  g_ws_bytes = ws_bytes;
  g_ws = dalloc<uint8_t>(ws_bytes);
}

void gemm_fp4(const Fp4Act& a, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  launch_check("gemm_fp4");
  float alpha = w.alpha_w / a.gin;  // dequant: (qa*sa/gin) * (qw*sw/gw)
  if (C)
    Fp4Gemm<T128, cutlass::bfloat16_t>::run(a.q, a.sf, w.q, w.sf, D, C, M, w.N, w.K, alpha, g_ws, g_ws_bytes, st);
  else
    Fp4Gemm<T128, void>::run(a.q, a.sf, w.q, w.sf, D, nullptr, M, w.N, w.K, alpha, g_ws, g_ws_bytes, st);
}

void gemm_fp8(const Fp8Act& a, const Fp8W& w, bf16* D, const bf16* C, int M, cudaStream_t st) {
  launch_check("gemm_fp8");
  if (C)
    Fp8Gemm<T128, true>::run(a.q, a.scale, w.q, w.scale, D, C, M, w.N, w.K, g_ws, g_ws_bytes, st);
  else
    Fp8Gemm<T128, false>::run(a.q, a.scale, w.q, w.scale, D, nullptr, M, w.N, w.K, g_ws, g_ws_bytes, st);
}

void gemm_bf16(const bf16* A, const bf16* W, bf16* D, int M, int N, int K, cudaStream_t st) {
  launch_check("gemm_bf16");
  using E = cutlass::bfloat16_t;
  if (gemm_swz(M)) {
    using G = Bf16GemmSwz<cutlass::bfloat16_t>;
    G g;
    G::Arguments args({M, N, K}, {(E*)A, K}, {(E*)W, K}, {(E*)D, N}, {(E*)D, N}, {1.f, 0.f});
    if (g.can_implement(args) != cutlass::Status::kSuccess) DIE("bf16 gemm can_implement M=%d N=%d K=%d", M, N, K);
    if (g(args, nullptr, st) != cutlass::Status::kSuccess) DIE("bf16 gemm run");
    return;
  }
  Bf16Gemm g;
  Bf16Gemm::Arguments args({M, N, K}, {(E*)A, K}, {(E*)W, K}, {(E*)D, N}, {(E*)D, N}, {1.f, 0.f});
  if (g.can_implement(args) != cutlass::Status::kSuccess) DIE("bf16 gemm can_implement M=%d N=%d K=%d", M, N, K);
  if (g(args, nullptr, st) != cutlass::Status::kSuccess) DIE("bf16 gemm run");
}

void gemm_bf16_f32(const bf16* A, const bf16* W, float* D, int M, int N, int K, cudaStream_t st) {
  launch_check("gemm_bf16_f32");
  using E = cutlass::bfloat16_t;
  if (gemm_swz(M)) {
    using G = Bf16GemmSwz<float>;
    G g;
    G::Arguments args({M, N, K}, {(E*)A, K}, {(E*)W, K}, {D, N}, {D, N}, {1.f, 0.f});
    if (g.can_implement(args) != cutlass::Status::kSuccess) DIE("bf16->f32 gemm can_implement M=%d N=%d K=%d", M, N, K);
    if (g(args, nullptr, st) != cutlass::Status::kSuccess) DIE("bf16->f32 gemm run");
    return;
  }
  Bf16GemmF g;
  Bf16GemmF::Arguments args({M, N, K}, {(E*)A, K}, {(E*)W, K}, {D, N}, {D, N}, {1.f, 0.f});
  if (g.can_implement(args) != cutlass::Status::kSuccess) DIE("bf16->f32 gemm can_implement M=%d N=%d K=%d", M, N, K);
  if (g(args, nullptr, st) != cutlass::Status::kSuccess) DIE("bf16->f32 gemm run");
}

// Offset of scale-factor byte (row r, k-block kb) in CUTLASS's Sm1xx K-major SF layout (128x4 atoms, K tiles inner).
// Verified against cute's tile_atom_to_shape_SF* in gemm_test.
size_t sf_offset_host(int r, int kb, int K) {
  int nkt = cdiv(K / 16, 4);
  return ((size_t)(r / 128) * nkt + kb / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (kb % 4);
}
size_t sf_bytes(int rows, int K) { return (size_t)cdiv(rows, 128) * cdiv(K / 16, 4) * 512; }

// cute reference for the SF layout (used by the test to validate sf_offset_host)
size_t sf_offset_cute(int r, int kb, int M, int N, int K, bool isA) {
  using Cfg = Fp4Gemm<T128, void>::Cfg;
  if (isA) {
    auto l = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
    return l(r, kb * 16, 0);
  } else {
    auto l = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
    return l(r, kb * 16, 0);
  }
}

// ================================================================================================ MXFP8 and grouped NVFP4
namespace fngemm {
template <class TileShape>
struct Mx8Gemm {
  using ElementA = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
  using ElementB = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
  using ElementD = cutlass::bfloat16_t;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, TileShape, Shape<_1, _1, _1>,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, cutlass::layout::RowMajor, 8, ElementD,
      cutlass::layout::RowMajor, 8, cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, cutlass::layout::RowMajor, 16,
      ElementB, cutlass::layout::ColumnMajor, 16, float, TileShape, Shape<_1, _1, _1>,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Main, Epi, void>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using Cfg = typename Main::Sm1xxBlkScaledConfig;

  static void run(const fp8* A, const uint8_t* SFA, const fp8* B, const uint8_t* SFB, bf16* D, int M, int N, int K,
                  void* ws, size_t ws_bytes, cudaStream_t st) {
    auto sA = cutlass::make_cute_packed_stride(typename Kernel::StrideA{}, {M, K, 1});
    auto sB = cutlass::make_cute_packed_stride(typename Kernel::StrideB{}, {N, K, 1});
    auto sD = cutlass::make_cute_packed_stride(typename Kernel::StrideD{}, {M, N, 1});
    auto lSFA = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
    auto lSFB = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
    typename Gemm::Arguments args{
        cutlass::gemm::GemmUniversalMode::kGemm,
        {M, N, K, 1},
        {(typename ElementA::DataType*)A, sA, (typename ElementB::DataType*)B, sB,
         (typename ElementA::ScaleFactorType*)SFA, lSFA, (typename ElementB::ScaleFactorType*)SFB, lSFB},
        {{1.f, 0.f}, nullptr, sD, (ElementD*)D, sD}};
    Gemm g;
    if (g.can_implement(args) != cutlass::Status::kSuccess) DIE("mx8 gemm can_implement M=%d N=%d K=%d", M, N, K);
    if (Gemm::get_workspace_size(args) > ws_bytes) DIE("mx8 gemm workspace");
    if (g.initialize(args, ws, st) != cutlass::Status::kSuccess) DIE("mx8 gemm init");
    if (g.run(st) != cutlass::Status::kSuccess) DIE("mx8 gemm run");
  }
};

// Grouped NVFP4 (ptr-array, device-side problem shapes): D_e = alpha_e * A_e W_e^T, bf16 out.
struct Fp4Grouped {
  using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
  using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
  using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
  using ElementD = cutlass::bfloat16_t;
  using TileShape = Shape<_128, _128, _128>;
  using Fusion = cutlass::epilogue::fusion::ScaledAcc<ElementD, float, float>;
  using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, TileShape, Shape<_1, _1, _1>,
      cutlass::epilogue::collective::EpilogueTileAuto, float, float, void, cutlass::layout::RowMajor*, 8, ElementD,
      cutlass::layout::RowMajor*, 8, cutlass::epilogue::collective::EpilogueScheduleAuto, Fusion>::CollectiveOp;
  using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      cutlass::arch::Sm120, cutlass::arch::OpClassBlockScaledTensorOp, ElementA, cutlass::layout::RowMajor*, 32,
      ElementB, cutlass::layout::ColumnMajor*, 32, float, TileShape, Shape<_1, _1, _1>,
      cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epi::SharedStorage))>,
      cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
  using Kernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, Main, Epi>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
  using StrideA = typename Kernel::InternalStrideA;
  using StrideB = typename Kernel::InternalStrideB;
  using StrideD = typename Kernel::InternalStrideD;
  using LayoutSFA = typename Kernel::CollectiveMainloop::InternalLayoutSFA;
  using LayoutSFB = typename Kernel::CollectiveMainloop::InternalLayoutSFB;
  using Cfg = typename Kernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
  using SF = typename Kernel::CollectiveMainloop::ElementSF;
  using EA = typename Gemm::ElementA;
  using EB = typename Gemm::ElementB;
};

struct GroupBufs {
  int cap = 0;
  typename Fp4Grouped::ProblemShape::UnderlyingProblemShape* shapes = nullptr;
  const Fp4Grouped::EA** pA = nullptr;
  const Fp4Grouped::EB** pB = nullptr;
  const Fp4Grouped::SF** pSFA = nullptr;
  const Fp4Grouped::SF** pSFB = nullptr;
  cutlass::bfloat16_t** pD = nullptr;
  const float** pAlpha = nullptr;
  Fp4Grouped::StrideA* sA = nullptr;
  Fp4Grouped::StrideB* sB = nullptr;
  Fp4Grouped::StrideD* sD = nullptr;
  Fp4Grouped::LayoutSFA* lSFA = nullptr;
  Fp4Grouped::LayoutSFB* lSFB = nullptr;
};

__global__ void grouped_setup_kernel(MoeGemmArgs a, GroupBufs g) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= a.E) return;
  int m = a.cnt[e], N = a.N, K = a.K;
  g.shapes[e] = make_shape(m, N, K);
  g.pA[e] = (const Fp4Grouped::EA*)(a.A + (size_t)a.offs[e] * (K / 2));
  g.pB[e] = (const Fp4Grouped::EB*)(a.W + (size_t)e * a.w_stride);
  g.pSFA[e] = (const Fp4Grouped::SF*)(a.SFA + a.sfoff[e]);
  g.pSFB[e] = (const Fp4Grouped::SF*)(a.SFW + (size_t)e * a.sfw_stride);
  g.pD[e] = (cutlass::bfloat16_t*)(a.D + (size_t)a.offs[e] * N);
  g.pAlpha[e] = a.alpha + e;
  int mm = m > 0 ? m : 1;
  g.sA[e] = cutlass::make_cute_packed_stride(Fp4Grouped::StrideA{}, {mm, K, 1});
  g.sB[e] = cutlass::make_cute_packed_stride(Fp4Grouped::StrideB{}, {N, K, 1});
  g.sD[e] = cutlass::make_cute_packed_stride(Fp4Grouped::StrideD{}, {mm, N, 1});
  g.lSFA[e] = Fp4Grouped::Cfg::tile_atom_to_shape_SFA(make_shape(mm, N, K, 1));
  g.lSFB[e] = Fp4Grouped::Cfg::tile_atom_to_shape_SFB(make_shape(mm, N, K, 1));
}
GroupBufs g_grp;
int g_nsm = 0;
}  // namespace fngemm
using namespace fngemm;

void gemm_mx8(const Mx8Act& a, const Mx8W& w, bf16* D, int M, cudaStream_t st) {
  launch_check("gemm_mx8");
  Mx8Gemm<T128>::run(a.q, a.sf, w.q, w.sf, D, M, w.N, w.K, g_ws, g_ws_bytes, st);
}

void gemm_fp4_grouped(const MoeGemmArgs& a, cudaStream_t st) {
  launch_check("gemm_fp4_grouped");
  using G = Fp4Grouped;
  if (g_grp.cap < a.E) {
    int c = a.E;
    g_grp.cap = c;
    g_grp.shapes = dalloc<typename G::ProblemShape::UnderlyingProblemShape>(c);
    g_grp.pA = (const G::EA**)dalloc<void*>(c);
    g_grp.pB = (const G::EB**)dalloc<void*>(c);
    g_grp.pSFA = (const G::SF**)dalloc<void*>(c);
    g_grp.pSFB = (const G::SF**)dalloc<void*>(c);
    g_grp.pD = (cutlass::bfloat16_t**)dalloc<void*>(c);
    g_grp.pAlpha = (const float**)dalloc<void*>(c);
    g_grp.sA = dalloc<G::StrideA>(c);
    g_grp.sB = dalloc<G::StrideB>(c);
    g_grp.sD = dalloc<G::StrideD>(c);
    g_grp.lSFA = dalloc<G::LayoutSFA>(c);
    g_grp.lSFB = dalloc<G::LayoutSFB>(c);
    CK(cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, 0));
  }
  grouped_setup_kernel<<<cdiv(a.E, 128), 128, 0, st>>>(a, g_grp);
  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = g_nsm;
  typename G::Gemm::Arguments args;
  decltype(args.epilogue.thread) fus;
  fus.alpha = 0.f;
  fus.alpha_ptr = nullptr;
  fus.alpha_ptr_array = g_grp.pAlpha;
  fus.dAlpha = {_0{}, _0{}, 1};
  args = typename G::Gemm::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {a.E, g_grp.shapes, nullptr},
      {g_grp.pA, g_grp.sA, g_grp.pB, g_grp.sB, g_grp.pSFA, g_grp.lSFA, g_grp.pSFB, g_grp.lSFB},
      {fus, nullptr, g_grp.sD, g_grp.pD, g_grp.sD},
      hw};
  G::Gemm g;
  size_t need = G::Gemm::get_workspace_size(args);
  if (need > g_ws_bytes) DIE("grouped gemm workspace %zu > %zu", need, g_ws_bytes);
  if (g.initialize(args, g_ws, st) != cutlass::Status::kSuccess) DIE("grouped gemm init");
  if (g.run(st) != cutlass::Status::kSuccess) DIE("grouped gemm run");
}

size_t sf32_offset_host(int r, int kb, int K) {
  int nkt = cdiv(K / 32, 4);
  return ((size_t)(r / 128) * nkt + kb / 4) * 512 + (r % 32) * 16 + ((r % 128) / 32) * 4 + (kb % 4);
}
size_t sf32_bytes(int rows, int K) { return (size_t)cdiv(rows, 128) * cdiv(K / 32, 4) * 512; }
size_t sf32_offset_cute(int r, int kb, int M, int N, int K, bool isA) {
  using Cfg = Mx8Gemm<T128>::Cfg;
  if (isA) {
    auto l = Cfg::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
    return l(r, kb * 32, 0);
  }
  auto l = Cfg::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));
  return l(r, kb * 32, 0);
}

// qsa_ugather2 (fn-decode c23, QSA_UG2): qwen4.metal's qsa_ugather (union tiles' K/V gather) as a pure copy with 16
// bytes per thread and a grid-stride loop over the tile's keys, so the grid no longer spans the tile's capacity
// (8,224 keys) when a tile holds ~2,050 (a lone decode row) or ~3,000 (4 prefill rows). Same source and destination
// indices, masks and virtual batch as qsa_ugather: the outputs it writes are the same bytes. Own file (IDEAS #84).
// grid threads (U, Y, Hkv * tiles): U = D * elem / 16 units of a key row, Y keys in flight per tile.
#include <metal_stdlib>
using namespace metal;

struct QsaUGatherArgs { int ratio, max_blocks, ns, ns2, P, D, nu, cap; };
template <bool KV8>
kernel void qsa_ugather2(device const uint4* Kc [[buffer(0)]], device const uint4* Vc [[buffer(1)]],
                         device const float* Ks [[buffer(2)]], device const float* Vs [[buffer(3)]],
                         device uint4* Kg [[buffer(4)]], device uint4* Vg [[buffer(5)]],
                         device float* Kgs [[buffer(6)]], device float* Vgs [[buffer(7)]],
                         device const int* ustart [[buffer(8)]], device const int* ulen [[buffer(9)]],
                         device const int* ulist [[buffer(10)]], device const int* ucnt [[buffer(11)]],
                         device const int* block_table [[buffer(12)]], device const int* pos [[buffer(13)]],
                         device const int* tseq [[buffer(14)]], device int* pos2 [[buffer(15)]],
                         device int* flag2 [[buffer(16)]], device uchar* gmask [[buffer(17)]],
                         constant QsaUGatherArgs& p [[buffer(18)]], device const int* sel [[buffer(19)]],
                         constant int2& one [[buffer(20)]], uint3 gid [[thread_position_in_grid]],
                         uint3 gsz [[threads_per_grid]]) {
  // one.x != 0: every tile of the step is one row (qsa_union not dispatched): the union is the row's own selection,
  // which qsa_select writes in ascending group order (one.y = K groups), each with row mask 1; ulist / ucnt unread.
  const int U = p.D * (KV8 ? 1 : 2) / 16;  // 16-byte units per key row
  const int c = gid.x, kh = gid.z / p.nu, u = gid.z % p.nu;
  const int t0 = ustart[u], n = ulen[u], nc = one.x ? one.y : ucnt[u];
  const int nb0 = (pos[t0] + 1) / p.ratio, plast = pos[t0 + n - 1];
  const int ntok = 4 * nc + (plast - nb0 * p.ratio + 1);
  if (c == 0 && gid.y == 0 && kh == 0) {
    for (int r = 0; r < n; r++) pos2[t0 + r] = ntok - 1;
    flag2[t0] = 4;
  }
  if (c >= U) return;
  const int bt0 = tseq[t0] * p.max_blocks;
  for (int idx = gid.y; idx < ntok; idx += gsz.y) {
    int tp;
    uint m;
    if (idx < 4 * nc) {
      const int e = one.x ? (sel[(size_t)t0 * one.y + idx / 4] | int(1u << 28)) : ulist[(size_t)u * p.cap + idx / 4];
      tp = (e & 0x0fffffff) * p.ratio + idx % 4;
      m = uint(e) >> 28;
    } else {
      tp = nb0 * p.ratio + (idx - 4 * nc);
      m = 0;
      for (int r = 0; r < n; r++) {  // row r's tail: [4 nb_r, p_r]
        const int pr = pos[t0 + r];
        m |= uint(tp >= (pr + 1) / p.ratio * p.ratio && tp <= pr) << r;
      }
    }
    const size_t si = (size_t)kh * p.ns + (size_t)block_table[bt0 + tp / 32] * 32 + tp % 32;
    const size_t di = (size_t)kh * p.ns2 + (size_t)u * p.P * 32 + idx;
    if (c == 0 && kh == 0) gmask[(size_t)u * p.P * 32 + idx] = uchar(m);
    Kg[di * U + c] = Kc[si * U + c];
    Vg[di * U + c] = Vc[si * U + c];
    if (KV8 && c == 0) { Kgs[di] = Ks[si]; Vgs[di] = Vs[si]; }
  }
}
template [[host_name("qsa_ugather2")]] kernel void qsa_ugather2<false>(device const uint4*, device const uint4*,
    device const float*, device const float*, device uint4*, device uint4*, device float*, device float*,
    device const int*, device const int*, device const int*, device const int*, device const int*, device const int*,
    device const int*, device int*, device int*, device uchar*, constant QsaUGatherArgs&, device const int*,
    constant int2&, uint3, uint3);
template [[host_name("qsa_ugather2_kv8")]] kernel void qsa_ugather2<true>(device const uint4*, device const uint4*,
    device const float*, device const float*, device uint4*, device uint4*, device float*, device float*,
    device const int*, device const int*, device const int*, device const int*, device const int*, device const int*,
    device const int*, device int*, device int*, device uchar*, constant QsaUGatherArgs&, device const int*,
    constant int2&, uint3, uint3);

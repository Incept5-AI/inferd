// GGUF block decoders shared by kernels/moe/moe_gg.metal and moe_gg_nax.metal (gap-gguf lane): ggml's block layouts
// (MIT, (c) the ggml authors; see NOTICE) as src/formats/gguf.h decodes them on the host. Include after <metal_stdlib>.
#pragma once

constant float kIQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline float gg_half(device const uchar* p) { return float(as_type<half>(ushort(p[0] | (ushort(p[1]) << 8)))); }

// ggml's get_scale_min_k4: the 6-bit scale and min of sub-block j (0..7) from the 12 packed bytes s
inline void gg_scale_min_k4(device const uchar* s, int j, thread int& sc, thread int& m) {
  if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
  else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}

// IQ4_XS's codebook in threadgroup memory (as llama.cpp's Metal IQ4 kernels keep it): a per-value lookup with a
// data-dependent index into `constant` memory cost the M6 ~5% at decode. Same values, so the same bytes. Every kernel
// calls this first, before any early return (it holds a barrier); other types skip it.
template <int ET>
inline void gg_tq_init(threadgroup float* tq, uint tid) {
  if (ET == 23) {
    if (tid < 16) tq[tid] = kIQ4NL[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 16 bytes at p into registers. Rows of Q4_K (144 B), Q5_K (176 B) and the 16-byte runs they are read in are 16-aligned;
// IQ4_XS (136 B) 8-aligned; Q6_K (210 B) and Q8_0 (34 B) only 2-aligned (loads sized to match).
inline void gg_ld16a(device const uchar* p, thread uchar* o) { *(thread uint4*)o = *(device const uint4*)p; }
inline void gg_ld16b(device const uchar* p, thread uchar* o) {
  *(thread uint2*)o = *(device const uint2*)p;
  *(thread uint2*)(o + 8) = *(device const uint2*)(p + 8);
}
inline void gg_ld16s(device const uchar* p, thread uchar* o) {
#pragma unroll
  for (int i = 0; i < 8; i++) *(thread ushort*)(o + 2 * i) = *(device const ushort*)(p + 2 * i);
}

// 16 consecutive weights of a native row at column k, decoded once: w_i = a * q[i] - b (b = 0 for the symmetric
// types), q[i] the quantised value as an exact float. ET: the ggml type id (8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 23 IQ4_XS).
// q: the quantised values (integers |q| <= 127, or IQ4_XS's codebook values), exact in half: half the registers of
// float, so a gate / up pair decoded once for several rows does not spill (the values, and every result, unchanged).
struct GG16 { half q[16]; float a, b; };
template <int ET>
inline void gg_dec16(device const uchar* row, int k, thread GG16& d, threadgroup const float* tq) {
  uchar q[16];
  d.b = 0;
  if (ET == 8) {  // Q8_0
    device const uchar* b = row + (k >> 5) * 34;
    gg_ld16s(b + 2 + (k & 31), q);
#pragma unroll
    for (int i = 0; i < 16; i++) d.q[i] = half(as_type<char>(q[i]));
    d.a = gg_half(b);
  } else if (ET == 12 || ET == 13) {  // Q4_K / Q5_K
    constexpr int BB = ET == 12 ? 144 : 176, QS = ET == 12 ? 16 : 48;
    device const uchar* b = row + (k >> 8) * BB;
    const int o = k & 255, j = o >> 5, l0 = o & 31, sh = (j & 1) * 4;
    int sc, m;
    gg_scale_min_k4(b + 4, j, sc, m);
    gg_ld16a(b + QS + (j >> 1) * 32 + l0, q);
    if (ET == 12) {
#pragma unroll
      for (int i = 0; i < 16; i++) d.q[i] = half((q[i] >> sh) & 15);
    } else {
      uchar h[16];
      gg_ld16a(b + 16 + l0, h);
#pragma unroll
      for (int i = 0; i < 16; i++) d.q[i] = half(((q[i] >> sh) & 15) | (((h[i] >> j) & 1) << 4));
    }
    d.a = gg_half(b) * float(sc);
    d.b = gg_half(b + 2) * float(m);
  } else if (ET == 14) {  // Q6_K
    device const uchar* b = row + (k >> 8) * 210;
    const int o = k & 255, hf = o >> 7, g = (o & 127) >> 5, l0 = o & 31;
    uchar h[16];
    gg_ld16s(b + hf * 64 + (g & 1) * 32 + l0, q);
    gg_ld16s(b + 128 + hf * 32 + l0, h);
    const int nsh = (g >> 1) * 4, hsh = 2 * g;
#pragma unroll
    for (int i = 0; i < 16; i++) d.q[i] = half((int)(((q[i] >> nsh) & 15) | (((h[i] >> hsh) & 3) << 4)) - 32);
    d.a = gg_half(b + 208) * float(((device const char*)b)[192 + (o >> 4)]);
  } else {  // IQ4_XS
    device const uchar* b = row + (k >> 8) * 136;
    const int o = k & 255, j = o >> 5, hi = (o >> 4) & 1;
    const int shw = b[2] | (b[3] << 8);
    const int ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 15) | (((shw >> (2 * j)) & 3) << 4);
    gg_ld16b(b + 8 + j * 16, q);
#pragma unroll
    for (int i = 0; i < 16; i++) d.q[i] = half(tq[hi ? q[i] >> 4 : q[i] & 15]);
    d.a = gg_half(b) * float(ls - 32);
  }
}
// sum_i w_i x[i] = a * sum_i q[i] x[i] - b * sx (sx = sum_i x[i]); the symmetric types skip the b term

// The gathered GEMMs' tile list (gg_tiles, kernels/moe/moe_gg.metal): tiles[0].x = the number of tiles, tiles[1 + t] =
// (expert, first sorted row, rows) of tile t, TM rows each. Written once per launch by one thread; each GEMM
// threadgroup reads its own entry (it used to walk every expert's offsets itself, all 128 threads, every threadgroup).
inline bool gg_tile(device const int4* tiles, uint y, thread int& e, thread int& r0, thread int& nr) {
  if ((int)y >= tiles[0].x) return false;
  const int4 t = tiles[1 + y];
  e = t.x, r0 = t.y, nr = t.z;
  return true;
}

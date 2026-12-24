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

// NVFP4 (ET 100, an inferd id, not a ggml type; nvfp4-mac lane, 16 Dec 2026): NVIDIA ModelOpt's routed experts as the
// checkpoint stores them, rows repacked without changing a value (src/formats/nvfp4.h):
//   row = 16-byte header (fp32 weight_scale_2, 12 zero bytes) + K / 256 blocks of 144 B: 128 B of e2m1 codes (two a
//   byte, even element in the low nibble, as the file) then the 16 e4m3 block scales of those 256 values (one per 16).
// w = e2m1(code) x e4m3(scale) x weight_scale_2. Decoded here as q = 2 x e2m1 (an integer: 0, 1, 2, 3, 4, 6, 8, 12 and
// their negatives) and a = fp32(e4m3 x weight_scale_2) x 0.5 (the 0.5 is exact). The activations stay bf16 (W4A16):
// NVIDIA's W4A4 also quantises them with the static input_scale, which is not read here.
// NVFP4 with a side table (ET 101, NVFP4_ROWHDR=0): the same rows without the 16-byte header; weight_scale_2 comes from
// the stack's table S (src/formats/nvfp4.h: 16-byte header {int Np}, then fp32 per (expert, part)), entry r / Np for
// global row r. a is formed from the same fp32 operands in the same order as ET 100, so every result is the same bits.
// Kernels take S as one more buffer (unused, unbound, for every other type) and pass gg_dec16 the row's entry.
constant constexpr int kNvHdr = 16, kNvBlk = 144;
template <int ET>
inline device const float* nv_s2(device const float* S, size_t r) {  // the s2 entry of global row r (ET 101 only)
  if (ET != 101) return nullptr;
  return S + 4 + uint(r) / uint(((device const int*)S)[0]);  // E x N < 2^31 (load_moe_native checks)
}
inline float nv_e4m3(uint b) {  // e4m3fn -> float (0x7f / 0xff are NaN in the format; the loader rejects them)
  const uint e = (b >> 3) & 15u, m = b & 7u;
  const float v = e ? as_type<float>(((e + 120u) << 23) | (m << 20)) : float(m) * 0x1p-9f;
  return (b & 0x80u) ? -v : v;
}
inline half nv_e2m1x2(uint c) {  // 2 x e2m1(c): magnitudes 0, 1, 2, 3, 4, 6, 8, 12 as nibbles of one constant
  const half v = half((0xC8643210u >> (4u * (c & 7u))) & 15u);
  return (c & 8u) ? -v : v;
}

// 16 consecutive weights of a native row at column k, decoded once: w_i = a * q[i] - b (b = 0 for the symmetric
// types), q[i] the quantised value as an exact float. ET: the ggml type id (8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 23 IQ4_XS),
// or 100 / 101 for NVFP4 (above; s2: ET 101's table entry for this row, nv_s2).
// q: the quantised values (integers |q| <= 127, or IQ4_XS's codebook values), exact in half: half the registers of
// float, so a gate / up pair decoded once for several rows does not spill (the values, and every result, unchanged).
struct GG16 { half q[16]; float a, b; };
template <int ET>
inline void gg_dec16(device const uchar* row, int k, thread GG16& d, threadgroup const float* tq,
                     device const float* s2 = nullptr) {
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
  } else if (ET == 100) {  // NVFP4
    device const uchar* b = row + kNvHdr + (k >> 8) * kNvBlk;
    const int o = k & 255;
    *(thread uint2*)q = *(device const uint2*)(b + (o >> 1));  // 8 bytes: 16 codes
#pragma unroll
    for (int i = 0; i < 8; i++) { d.q[2 * i] = nv_e2m1x2(q[i] & 15u); d.q[2 * i + 1] = nv_e2m1x2(q[i] >> 4); }
    d.a = nv_e4m3(b[128 + (o >> 4)]) * *(device const float*)row * 0.5f;
  } else if (ET == 101) {  // NVFP4, s2 from the side table: ET 100's decode at the row's start, the same a
    device const uchar* b = row + (k >> 8) * kNvBlk;
    const int o = k & 255;
    *(thread uint2*)q = *(device const uint2*)(b + (o >> 1));  // 8-aligned: rows of K / 256 x 144 B, o % 16 == 0
#pragma unroll
    for (int i = 0; i < 8; i++) { d.q[2 * i] = nv_e2m1x2(q[i] & 15u); d.q[2 * i + 1] = nv_e2m1x2(q[i] >> 4); }
    d.a = nv_e4m3(b[128 + (o >> 4)]) * *s2 * 0.5f;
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

// gg_dec16's codes straight to int8 (lane pf082m, 21 Dec): the same codes, a and b, without the half round trip
// (code -> half -> int -> char was two conversions a value in the staging loop) and, for IQ4_XS, the codebook as int8
// in threadgroup memory (tqc, gg_tqc_init). The NVFP4 types keep gg_dec16 (their codes are not integers).
template <int ET>
inline void gg_tqc_init(threadgroup char* tqc, uint tid) {
  if (ET == 23) {
    if (tid < 16) tqc[tid] = (char)(int)kIQ4NL[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
template <int ET>
inline void gg_dec16c(device const uchar* row, int k, thread char* c, thread float& a, thread float& bb,
                      threadgroup const char* tqc) {
  uchar q[16];
  bb = 0;
  if (ET == 8) {
    device const uchar* b = row + (k >> 5) * 34;
    gg_ld16s(b + 2 + (k & 31), q);
#pragma unroll
    for (int i = 0; i < 16; i++) c[i] = as_type<char>(q[i]);
    a = gg_half(b);
  } else if (ET == 12 || ET == 13) {
    constexpr int BB = ET == 12 ? 144 : 176, QS = ET == 12 ? 16 : 48;
    device const uchar* b = row + (k >> 8) * BB;
    const int o = k & 255, j = o >> 5, l0 = o & 31, sh = (j & 1) * 4;
    int sc, m;
    gg_scale_min_k4(b + 4, j, sc, m);
    gg_ld16a(b + QS + (j >> 1) * 32 + l0, q);
    thread uint* qw = (thread uint*)q;
    thread uint* cw = (thread uint*)c;
    if (ET == 12) {
#pragma unroll
      for (int w = 0; w < 4; w++) cw[w] = (qw[w] >> sh) & 0x0F0F0F0Fu;
    } else {
      uchar h[16];
      gg_ld16a(b + 16 + l0, h);
      thread uint* hw = (thread uint*)h;
#pragma unroll
      for (int w = 0; w < 4; w++) cw[w] = ((qw[w] >> sh) & 0x0F0F0F0Fu) | (((hw[w] >> j) & 0x01010101u) << 4);
    }
    a = gg_half(b) * float(sc);
    bb = gg_half(b + 2) * float(m);
  } else if (ET == 14) {
    device const uchar* b = row + (k >> 8) * 210;
    const int o = k & 255, hf = o >> 7, g = (o & 127) >> 5, l0 = o & 31;
    uchar h[16];
    gg_ld16s(b + hf * 64 + (g & 1) * 32 + l0, q);
    gg_ld16s(b + 128 + hf * 32 + l0, h);
    const int nsh = (g >> 1) * 4, hsh = 2 * g;
#pragma unroll
    for (int i = 0; i < 16; i++) c[i] = (char)((int)(((q[i] >> nsh) & 15) | (((h[i] >> hsh) & 3) << 4)) - 32);
    a = gg_half(b + 208) * float(((device const char*)b)[192 + (o >> 4)]);
  } else {  // IQ4_XS (ET 23)
    device const uchar* b = row + (k >> 8) * 136;
    const int o = k & 255, j = o >> 5, hi = (o >> 4) & 1;
    const int shw = b[2] | (b[3] << 8);
    const int ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 15) | (((shw >> (2 * j)) & 3) << 4);
    gg_ld16b(b + 8 + j * 16, q);
    const int s4 = hi ? 4 : 0;
#pragma unroll
    for (int i = 0; i < 16; i++) c[i] = tqc[(q[i] >> s4) & 15];
    a = gg_half(b) * float(ls - 32);
  }
}

// The gathered GEMMs' tile list (gg_tiles, kernels/moe/moe_gg.metal): tiles[0].x = the number of tiles, tiles[1 + t] =
// (expert, first sorted row, rows) of tile t, TM rows each. Written once per launch by one thread; each GEMM
// threadgroup reads its own entry (it used to walk every expert's offsets itself, all 128 threads, every threadgroup).
inline bool gg_tile(device const int4* tiles, uint y, thread int& e, thread int& r0, thread int& nr) {
  if ((int)y >= tiles[0].x) return false;
  const int4 t = tiles[1 + y];
  e = t.x, r0 = t.y, nr = t.z;
  return true;
}

// GG_PF (lane pf082m, 22 Dec): gg_dec16c split into a load of the raw bytes (gg_raw_ld, issued a K slice ahead, before
// the slice's matmuls, so its DRAM latency overlaps them: Splash's payload prefetch) and the decode from registers
// (gg_dec16r): the same bytes and the same expressions as gg_dec16c, so the same codes, a and b. Q4_K, Q5_K, IQ4_XS.
struct GGRaw { uint4 h, q, x; };
template <int ET>
inline void gg_raw_ld(device const uchar* row, int k, thread GGRaw& r) {
  const int o = k & 255, j = o >> 5, l0 = o & 31;
  if (ET == 12) {
    device const uchar* b = row + (k >> 8) * 144;
    r.h = *(device const uint4*)b;
    r.q = *(device const uint4*)(b + 16 + (j >> 1) * 32 + l0);
  } else if (ET == 13) {
    device const uchar* b = row + (k >> 8) * 176;
    r.h = *(device const uint4*)b;
    r.q = *(device const uint4*)(b + 48 + (j >> 1) * 32 + l0);
    r.x = *(device const uint4*)(b + 16 + l0);
  } else {  // IQ4_XS: 8-byte header, 16 code bytes (8-aligned)
    device const uchar* b = row + (k >> 8) * 136;
    r.h.xy = *(device const uint2*)b;
    r.q.xy = *(device const uint2*)(b + 8 + j * 16);
    r.q.zw = *(device const uint2*)(b + 8 + j * 16 + 8);
  }
}
inline float gg_half_t(thread const uchar* p) { return float(as_type<half>(ushort(p[0] | (ushort(p[1]) << 8)))); }
inline void gg_scale_min_k4_t(thread const uchar* s, int j, thread int& sc, thread int& m) {
  if (j < 4) { sc = s[j] & 63; m = s[j + 4] & 63; }
  else { sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4); m = (s[j + 4] >> 4) | ((s[j] >> 6) << 4); }
}
template <int ET>
inline void gg_dec16r(thread const GGRaw& r, int k, thread char* c, thread float& a, thread float& bb,
                      threadgroup const char* tqc) {
  const int o = k & 255, j = o >> 5;
  thread const uchar* hb = (thread const uchar*)&r.h;
  bb = 0;
  if (ET == 12 || ET == 13) {
    const int sh = (j & 1) * 4;
    int sc, m;
    gg_scale_min_k4_t(hb + 4, j, sc, m);
    thread const uint* qw = (thread const uint*)&r.q;
    thread uint* cw = (thread uint*)c;
    if (ET == 12) {
#pragma unroll
      for (int w = 0; w < 4; w++) cw[w] = (qw[w] >> sh) & 0x0F0F0F0Fu;
    } else {
      thread const uint* hw = (thread const uint*)&r.x;
#pragma unroll
      for (int w = 0; w < 4; w++) cw[w] = ((qw[w] >> sh) & 0x0F0F0F0Fu) | (((hw[w] >> j) & 0x01010101u) << 4);
    }
    a = gg_half_t(hb) * float(sc);
    bb = gg_half_t(hb + 2) * float(m);
  } else {
    const int hi = (o >> 4) & 1;
    const int shw = hb[2] | (hb[3] << 8);
    const int ls = ((hb[4 + (j >> 1)] >> (4 * (j & 1))) & 15) | (((shw >> (2 * j)) & 3) << 4);
    thread const uchar* q = (thread const uchar*)&r.q;
    const int s4 = hi ? 4 : 0;
#pragma unroll
    for (int i = 0; i < 16; i++) c[i] = tqc[(q[i] >> s4) & 15];
    a = gg_half_t(hb) * float(ls - 32);
  }
}

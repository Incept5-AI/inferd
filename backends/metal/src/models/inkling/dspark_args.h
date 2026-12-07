// Argument structs shared by kernels/model/inkling_dspark.metal and src/models/inkling/dspark.h (Inkling 2's DSpark
// drafter, 22 Nov 2026). Plain int/float structs: the same layout in Metal and C++.
#pragma once

struct DsMix { int D, rows, cap; float eps; };                            // taps -> mixtures [3][rows][D] + Markov ring
struct DsCtx { int Hkv, Dh, L, cap, kv_layer; float eps, theta; };      // context K / V into the rings
// block forward: W rows per sequence (anchor + masks); layer = the draft layer the attention reads; win = context
// positions attended (sliding_window - 1); cap = ring rows per slot
struct DsBlk { int D, W, H, Hkv, Dh, L, layer, cap, win; float eps, theta, scale; };
struct DsMk { int D, W, rank, Vu, step, ring; float cap; };              // Markov head step (ring: Markov ring rows)

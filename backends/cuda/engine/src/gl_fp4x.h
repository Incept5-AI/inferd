// gl_fp4x.cu: Glimmer fast-prefill NVFP4 GEMMs (lane pf082s). See the .cu header.
#pragma once
#include "common.h"
#include "gemm.h"

int gl_fp4x_cfg();  // GL_FP4_CFG: tile config (0 = 128x128x128 auto, 1 = 128x128x256, 2 = pingpong, 3 = 256x128 if built)
// D = bf16(w.alpha_w * acc * rs[m]): activations quantised with one global scale per row (rs[m] = 1 / that scale)
void gl_gemm_fp4_rows(const uint8_t* A, const uint8_t* SFA, const float* rs, const Fp4W& w, bf16* D, int M,
                      cudaStream_t st, int cfg = -1);
// gemm_fp4 (no C) on a chosen tile config: cfg 0 = gemm_fp4's own configuration
void gl_gemm_fp4_cfg(const Fp4Act& a, const Fp4W& w, bf16* D, int M, cudaStream_t st, int cfg = -1);
int gl_fp4x_stages(int cfg, bool rows);  // the mainloop stage count of a config (cfg 0 only; -1 otherwise)

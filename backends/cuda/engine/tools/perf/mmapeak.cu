// mmapeak: register-only mma.sync m16n8k16 throughput (bf16 and f16 inputs, fp32 accumulate) on this GPU: the ceiling
// for the exact preset's bf16 tile GEMM (exact_tc). usage: nvcc -O3 -arch=sm_121a mmapeak.cu -o mmapeak && ./mmapeak
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
template <bool BF>
__global__ void k(float* out, int iters) {
  float c[8][4] = {};
  uint32_t a0 = threadIdx.x, a1 = a0 * 3, a2 = a0 * 5, a3 = a0 * 7, b0 = a0 * 11, b1 = a0 * 13;
  for (int i = 0; i < iters; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      if (BF)
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      else
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                     : "+f"(c[j][0]), "+f"(c[j][1]), "+f"(c[j][2]), "+f"(c[j][3])
                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
  float s = 0;
  for (int j = 0; j < 8; j++) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
  if (s == 12345.f) out[0] = s;
}
template <bool BF>
void run(const char* name) {
  float* o;
  cudaMalloc(&o, 4);
  int sms;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  const int iters = 20000, blocks = sms * 4, threads = 256;
  k<BF><<<blocks, threads>>>(o, 100);
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0), cudaEventCreate(&e1);
  cudaEventRecord(e0);
  k<BF><<<blocks, threads>>>(o, iters);
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  float ms;
  cudaEventElapsedTime(&ms, e0, e1);
  const double flop = 2.0 * 16 * 8 * 16 * 8 * (double)iters * blocks * (threads / 32);
  printf("%s: %.1f TFLOPS\n", name, flop / ms * 1e-9);
}
int main() {
  run<true>("mma.sync m16n8k16 bf16 -> f32");
  run<false>("mma.sync m16n8k16 f16 -> f32");
  return 0;
}

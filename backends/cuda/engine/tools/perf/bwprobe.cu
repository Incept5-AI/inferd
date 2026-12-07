// bwprobe: achievable read bandwidth on this GPU (GB10: unified LPDDR5X, 273 GB/s nominal).
// Streams a buffer of N GiB with 16-byte loads, many CTAs, reduction to defeat DCE. Prints GB/s per config.
#include <cstdio>
#include <cuda_runtime.h>
__global__ void rd(const uint4* __restrict__ p, size_t n, unsigned* out) {
  unsigned acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint4 v = __ldg(p + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x12345678) out[0] = acc;
}
int main(int argc, char** argv) {
  double gib = argc > 1 ? atof(argv[1]) : 4;
  size_t bytes = (size_t)(gib * (1ull << 30)), n = bytes / 16;
  uint4* p; unsigned* o;
  cudaMalloc(&p, bytes); cudaMalloc(&o, 4); cudaMemset(p, 1, bytes);
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
  for (int bpsm : {2, 4, 8, 16, 32}) for (int th : {256, 512}) {
    int grid = sms * bpsm;
    rd<<<grid, th>>>(p, n, o);
    cudaEventRecord(a);
    for (int r = 0; r < 5; r++) rd<<<grid, th>>>(p, n, o);
    cudaEventRecord(b); cudaEventSynchronize(b);
    float ms; cudaEventElapsedTime(&ms, a, b);
    printf("grid %5d x %3d: %.1f GB/s\n", grid, th, 5.0 * bytes / (ms * 1e6));
  }
  return 0;
}

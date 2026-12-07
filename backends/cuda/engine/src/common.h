// Shared helpers for the Spark engine (CUDA, GB10 / sm_121a).
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

#define CK(x)                                                                                   \
  do {                                                                                          \
    cudaError_t e_ = (x);                                                                       \
    if (e_ != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA %s:%d: %s (%s)\n", __FILE__, __LINE__, cudaGetErrorString(e_), #x); \
      abort();                                                                                  \
    }                                                                                           \
  } while (0)

#define DIE(...)                      \
  do {                                \
    fprintf(stderr, "fatal: ");       \
    fprintf(stderr, __VA_ARGS__);     \
    fprintf(stderr, "\n");            \
    abort();                          \
  } while (0)

typedef __nv_bfloat16 bf16;
typedef __nv_fp8_e4m3 fp8;

static inline size_t align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }
__host__ __device__ constexpr inline int cdiv(int a, int b) { return (a + b - 1) / b; }

static inline int env_int(const char* k, int d) {
  const char* v = getenv(k);
  return v && *v ? atoi(v) : d;
}

// Device allocation that we track for reporting.
struct DevMem {
  static size_t& total() {
    static size_t t = 0;
    return t;
  }
};
template <typename T>
static T* dalloc(size_t n) {
  void* p = nullptr;
  size_t bytes = align_up(std::max<size_t>(n * sizeof(T), 1), 256);
  CK(cudaMalloc(&p, bytes));
  static int poison = getenv("DPOISON") ? atoi(getenv("DPOISON")) : -1;  // debug: fill new allocations
  if (poison >= 0) CK(cudaMemset(p, poison, bytes));
  DevMem::total() += bytes;
  return (T*)p;
}

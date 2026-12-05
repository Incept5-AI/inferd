// Check selection and 8-bit KV attention at each budget against CPU references.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

static bool check_attention(id<MTLDevice> device, id<MTLLibrary> library, id<MTLCommandQueue> queue,
                            id<MTLBuffer> selected, const std::vector<int>& groups, int pos) {
  constexpr int dim = 256, heads = 12, rows = 1, row = 0, splits = 1;
  const int pages = pos / 32 + 1;
  const int slots = pages * 32;
  std::vector<int8_t> values(slots * dim), keys(slots * dim);
  for (int i = 0; i < slots; ++i)
    std::fill_n(values.begin() + i * dim, dim, int8_t(i % 7 + 1));
  std::vector<uint16_t> query(heads * dim);
  std::vector<float> scales(slots, 1.0);
  std::vector<int> table(pages);
  std::iota(table.begin(), table.end(), 0);
  auto buffer = [&](const auto& data) {
    return [device newBufferWithBytes:data.data() length:data.size() * sizeof(data.front())
                              options:MTLResourceStorageModeShared];
  };
  id<MTLBuffer> partials = [device newBufferWithLength:heads * (dim + 2) * sizeof(float)
                                              options:MTLResourceStorageModeShared];
  NSError* error = nil;
  id<MTLFunction> kernel = [library newFunctionWithName:@"qsa_nx_kv8"];
  if (!kernel) return false;
  id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:kernel error:&error];
  if (!pipe) { NSLog(@"%@", error); return false; }
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
  struct {
    int rows, heads, kv_heads, dim, pages, splits, chunk, proj_stride;
    float scale;
    int qtiles, own_splits, slots, window, gated;
  } geometry{rows, heads, 1, dim, pages, splits, slots, 0, 1.0f, 1, 0, slots, 0, 0};
  struct { int k, ratio, dense_end; } qsa{int(groups.size()), 4, 0};
  [enc setComputePipelineState:pipe];
  [enc setBuffer:buffer(query) offset:0 atIndex:0];
  [enc setBuffer:buffer(keys) offset:0 atIndex:1];
  [enc setBuffer:buffer(values) offset:0 atIndex:2];
  [enc setBuffer:buffer(table) offset:0 atIndex:3];
  [enc setBytes:&pos length:sizeof pos atIndex:4];
  [enc setBytes:&row length:sizeof row atIndex:5];
  [enc setBuffer:partials offset:0 atIndex:6];
  [enc setBytes:&geometry length:sizeof geometry atIndex:7];
  [enc setBytes:&row length:sizeof row atIndex:8];
  id<MTLBuffer> scaleBuffer = buffer(scales);
  [enc setBuffer:scaleBuffer offset:0 atIndex:9];
  [enc setBuffer:scaleBuffer offset:0 atIndex:10];
  [enc setBuffer:selected offset:0 atIndex:11];
  [enc setBytes:&qsa length:sizeof qsa atIndex:12];
  [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
  [enc endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return false; }
  // Zero Q and K give uniform weights across the selected full blocks and the partial tail.
  // Check the partial weighted sum and its token count separately.
  const int tail = (pos + 1) % 4;
  const int expected_count = 4 * int(groups.size()) + tail;
  int expected_sum = 0;
  for (int g : groups)
    for (int offset = 0; offset < 4; ++offset) expected_sum += values[(g * 4 + offset) * dim];
  for (int p = pos + 1 - tail; p <= pos; ++p) expected_sum += values[p * dim];
  const auto* part = static_cast<const float*>(partials.contents);
  for (int head = 0; head < heads; ++head) {
    const auto* row_part = part + head * (dim + 2);
    if (row_part[dim + 1] != expected_count) return false;
    for (int d = 0; d < dim; ++d)
      if (!(std::fabs(row_part[d] - expected_sum) < 0.5f)) return false;
  }
  return true;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    NSError* error = nil;
    NSURL* libraryPath = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
    id<MTLLibrary> library = [device newLibraryWithURL:libraryPath error:&error];
    id<MTLFunction> kernel = [library newFunctionWithName:@"qsa_select_v8"];
    if (!kernel) { NSLog(@"QSA kernel unavailable: %@", error); return 3; }
    id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithFunction:kernel error:&error];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    if (!pipe || !queue || pipe.maxTotalThreadsPerThreadgroup < 1024) {
      NSLog(@"Could not run QSA kernel: %@", error);
      return 4;
    }
    constexpr int groups = 4096, pos = groups * 4 + 2, row = 0;
    std::vector<float> score(groups);
    std::vector<int> host(groups);
    for (int i = 0; i < groups; ++i) score[i] = 1 + (i * 73) % 263;
    std::iota(host.begin(), host.end(), 0);
    std::stable_sort(host.begin(), host.end(), [&](int a, int b) { return score[a] > score[b]; });
    id<MTLBuffer> scores = [device newBufferWithBytes:score.data() length:groups * sizeof(float)
                                             options:MTLResourceStorageModeShared];
    for (int k : {512, 1024, 2048}) {
      constexpr int sentinel = -1234;
      std::vector<int> initial(k + 8, sentinel);
      id<MTLBuffer> result = [device newBufferWithBytes:initial.data() length:initial.size() * sizeof(int)
                                               options:MTLResourceStorageModeShared];
      id<MTLCommandBuffer> cb = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      struct { int k, ratio, row0, nsc; } args{k, 4, 0, groups};
      [enc setComputePipelineState:pipe];
      [enc setBuffer:scores offset:0 atIndex:0];
      [enc setBytes:&row length:sizeof row atIndex:1];
      [enc setBytes:&pos length:sizeof pos atIndex:2];
      [enc setBuffer:result offset:0 atIndex:3];
      [enc setBytes:&args length:sizeof args atIndex:4];
      [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return 5; }
      std::vector<int> expected(host.begin(), host.begin() + k);
      std::sort(expected.begin(), expected.end());
      const auto* selected = static_cast<const int*>(result.contents);
      if (!std::equal(expected.begin(), expected.end(), selected) ||
          !std::all_of(selected + k, selected + initial.size(), [](int v) { return v == sentinel; })) return 6;
      if (!check_attention(device, library, queue, result, expected, pos)) {
        std::fprintf(stderr, "Attention output differs from the CPU reference at QSA budget %d\n", k * 4);
        return 7;
      }
      std::printf("QSA budget %d: checked %d selected blocks and 8-bit KV attention\n", k * 4, k);
    }
  }
}

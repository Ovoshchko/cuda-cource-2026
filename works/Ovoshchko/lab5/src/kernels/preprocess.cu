#include <cuda_runtime.h>

#include "cuda_utils.h"
#include "kernels/preprocess.h"

namespace lab5 {
namespace {

__global__ void PreprocessKernel(const RawImage *input, float *output,
                                 float3 mean, float3 stddev) {
  constexpr int side = kImageSize;
  const auto &image = input[blockIdx.x];
  const int c = blockIdx.y;
  const auto t = image.transform;
  const float mu = c == 0 ? mean.x : (c == 1 ? mean.y : mean.z);
  const float sigma = c == 0 ? stddev.x : (c == 1 ? stddev.y : stddev.z);
  for (int i = threadIdx.x; i < side * side; i += blockDim.x) {
    const int x = (t.flip ? side - 1 - i % side : i % side) + t.dx;
    const int y = i / side + t.dy;
    const float value =
        x >= 0 && x < side && y >= 0 && y < side
            ? image.pixels[(c * side + y) * side + x] / kMaxPixelValue
            : 0.0f;
    output[std::size_t{blockIdx.x} * kImageElements + c * side * side + i] =
        (value - mu) / sigma;
  }
}

}  // namespace

void PreprocessImages(const RawImage *input, float *output, std::size_t count,
                      bool normalized, CudaStream stream) {
  if (!count) {
    return;
  }
  const auto mean = normalized ? make_float3(kChannelMean[0], kChannelMean[1],
                                             kChannelMean[2])
                               : make_float3(0, 0, 0);
  const auto stddev =
      normalized ? make_float3(kChannelStd[0], kChannelStd[1], kChannelStd[2])
                 : make_float3(1, 1, 1);
  PreprocessKernel<<<dim3(count, kImageChannels), 256, 0, stream>>>(
      input, output, mean, stddev);
  CheckCuda(cudaGetLastError(), "PreprocessKernel");
}

}  // namespace lab5

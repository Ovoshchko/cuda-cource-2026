#include <cuda_runtime.h>

#include "config/kernels.h"
#include "cuda_utils.h"
#include "kernels/kernels.h"

namespace lab5 {
namespace {

template <typename T>
__global__ void ScanBlocks(const T *input, std::size_t count,
                           std::size_t *offsets, std::size_t *block_sums) {
  __shared__ std::size_t values[scan_threads_constant];
  const unsigned int t = threadIdx.x;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + t;
  values[t] = i < count ? input[i] : 0;
  __syncthreads();

  for (unsigned int stride = 1; stride < scan_threads_constant; stride *= 2) {
    const unsigned int end = (t + 1) * 2 * stride - 1;
    if (end < scan_threads_constant) {
      values[end] += values[end - stride];
    }
    __syncthreads();
  }

  if (t == 0) {
    if (block_sums != nullptr) {
      block_sums[blockIdx.x] = values[scan_threads_constant - 1];
    }
    values[scan_threads_constant - 1] = 0;
  }
  __syncthreads();

  for (unsigned int stride = scan_threads_constant / 2; stride > 0;
       stride /= 2) {
    const unsigned int end = (t + 1) * 2 * stride - 1;
    if (end < scan_threads_constant) {
      const auto left = values[end - stride];
      values[end - stride] = values[end];
      values[end] += left;
    }
    __syncthreads();
  }

  if (i < count) {
    offsets[i] = values[t];
  }
}

__global__ void AddBlockOffsets(std::size_t *offsets, std::size_t count,
                                const std::size_t *block_offsets) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count) {
    offsets[i] += block_offsets[blockIdx.x];
  }
}

template <typename T>
void Scan(const T *input, std::size_t count, std::size_t *offsets,
          cudaStream_t stream) {
  const auto blocks = BlocksFor(count, scan_threads_constant);
  auto block_sums = AllocateDevice<std::size_t>(blocks > 1 ? blocks : 0);
  ScanBlocks<<<blocks, scan_threads_constant, 0, stream>>>(
      input, count, offsets, block_sums.get());
  CheckCuda(cudaGetLastError(), "ScanBlocks");

  if (blocks > 1) {
    auto block_offsets = AllocateDevice<std::size_t>(blocks);
    Scan(block_sums.get(), blocks, block_offsets.get(), stream);
    AddBlockOffsets<<<blocks, scan_threads_constant, 0, stream>>>(
        offsets, count, block_offsets.get());
    CheckCuda(cudaGetLastError(), "AddBlockOffsets");
  }
}

__global__ void ScatterErrorsKernel(const int *mask, const std::size_t *offsets,
                                    std::size_t count, std::size_t *indices) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count && mask[i] != 0) {
    indices[offsets[i]] = i;
  }
}

__global__ void CompactCount(const int *mask, const std::size_t *offsets,
                             std::size_t count, std::size_t *length) {
  *length = offsets[count - 1] + mask[count - 1];
}

}  // namespace

void ExclusiveScan(const int *mask, std::size_t count, std::size_t *offsets,
                   CudaStream stream) {
  if (count != 0) {
    Scan(mask, count, offsets, stream);
  }
}

void ScatterErrors(const int *mask, const std::size_t *offsets,
                   std::size_t count, std::size_t *indices, CudaStream stream) {
  if (count != 0) {
    ScatterErrorsKernel<<<BlocksFor(count, scan_threads_constant),
                          scan_threads_constant, 0, stream>>>(mask, offsets,
                                                              count, indices);
    CheckCuda(cudaGetLastError(), "ScatterErrors");
  }
}

std::vector<std::size_t> CompactErrors(const int *mask, std::size_t count,
                                       CudaStream stream) {
  if (count == 0) {
    return {};
  }

  auto offsets = AllocateDevice<std::size_t>(count);
  auto device_length = AllocateDevice<std::size_t>(1);
  ExclusiveScan(mask, count, offsets.get(), stream);
  CompactCount<<<1, 1, 0, stream>>>(mask, offsets.get(), count,
                                    device_length.get());
  CheckCuda(cudaGetLastError(), "CompactCount");

  std::size_t length = 0;
  CopyCuda(&length, device_length.get(), 1, cudaMemcpyDeviceToHost, stream);
  CheckCuda(cudaStreamSynchronize(stream), "read compacted length");
  if (length == 0) {
    return {};
  }

  auto indices = AllocateDevice<std::size_t>(length);
  ScatterErrors(mask, offsets.get(), count, indices.get(), stream);
  std::vector<std::size_t> result(length);
  CopyCuda(result.data(), indices.get(), length, cudaMemcpyDeviceToHost,
           stream);
  CheckCuda(cudaStreamSynchronize(stream), "read compacted indices");
  return result;
}

}  // namespace lab5

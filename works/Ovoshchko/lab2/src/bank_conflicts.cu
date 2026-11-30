#include "bank_conflicts.h"

namespace {

template <unsigned int Stride>
__global__ void ReadSharedColumns(float *output) {
  __shared__ float values[bank_test_lanes][Stride];
  const auto lane = threadIdx.x;
  for (unsigned int row = 0; row < bank_test_lanes; ++row) {
    values[row][lane] =
        static_cast<float>(blockIdx.x + row * bank_test_lanes + lane);
  }
  __syncthreads();

  const volatile float *row = values[lane];
  float sum = 0.0f;
#pragma unroll 1
  for (unsigned int i = 0; i < bank_test_reads; ++i) {
    sum += row[i % bank_test_lanes];
  }
  output[blockIdx.x * bank_test_lanes + lane] = sum;
}

}  // namespace

cudaError_t RunBankConflictKernel(float *output, unsigned int blocks,
                                  bool padded) {
  if (padded) {
    ReadSharedColumns<bank_test_lanes + 1><<<blocks, bank_test_lanes>>>(output);
  } else {
    ReadSharedColumns<bank_test_lanes><<<blocks, bank_test_lanes>>>(output);
  }
  return cudaGetLastError();
}

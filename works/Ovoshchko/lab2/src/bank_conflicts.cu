#include "bank_conflicts.h"

namespace {

template <unsigned int Stride>
__global__ void ReadSharedColumns(float *output) {
  __shared__ float values[kBankTestLanes][Stride];
  const auto lane = threadIdx.x;
  for (unsigned int row = 0; row < kBankTestLanes; ++row) {
    values[row][lane] =
        static_cast<float>(blockIdx.x + row * kBankTestLanes + lane);
  }
  __syncthreads();

  const volatile float *row = values[lane];
  float sum = 0.0f;
#pragma unroll 1
  for (unsigned int i = 0; i < kBankTestReads; ++i) {
    sum += row[i % kBankTestLanes];
  }
  output[blockIdx.x * kBankTestLanes + lane] = sum;
}

}  // namespace

cudaError_t RunBankConflictKernel(float *output, unsigned int blocks,
                                  bool padded) {
  if (padded) {
    ReadSharedColumns<kBankTestLanes + 1><<<blocks, kBankTestLanes>>>(output);
  } else {
    ReadSharedColumns<kBankTestLanes><<<blocks, kBankTestLanes>>>(output);
  }
  return cudaGetLastError();
}

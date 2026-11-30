#pragma once

#include <cuda_runtime_api.h>

inline constexpr unsigned int kBankTestLanes = 32;
inline constexpr unsigned int kBankTestReads = 2048;
static_assert(kBankTestReads % kBankTestLanes == 0);

cudaError_t RunBankConflictKernel(float *output, unsigned int blocks,
                                  bool padded);

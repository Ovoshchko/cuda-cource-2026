#pragma once

#include <cuda_runtime_api.h>

inline constexpr unsigned int bank_test_lanes = 32;
inline constexpr unsigned int bank_test_reads = 2048;
static_assert(bank_test_reads % bank_test_lanes == 0);

cudaError_t RunBankConflictKernel(float *output, unsigned int blocks,
                                  bool padded);

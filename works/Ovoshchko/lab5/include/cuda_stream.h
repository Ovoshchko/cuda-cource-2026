#pragma once

struct CUstream_st;

namespace lab5 {

// CUDA's cudaStream_t is a pointer to this opaque type.
using CudaStream = CUstream_st *;

}  // namespace lab5

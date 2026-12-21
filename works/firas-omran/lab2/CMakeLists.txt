cmake_minimum_required(VERSION 3.20)
project(lab2 LANGUAGES CXX CUDA)

add_library(matmul STATIC src/kernels.cu)
add_executable(submission src/main.cu)
target_link_libraries(submission PRIVATE matmul)

set_target_properties(matmul submission PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)

option(LAB2_BUILD_BENCHMARK "Build the cuBLAS and shared-memory experiments" OFF)
if(LAB2_BUILD_BENCHMARK)
  find_package(CUDAToolkit REQUIRED)
  add_executable(lab2_bench src/benchmark.cu src/bank_conflicts.cu)
  target_link_libraries(lab2_bench PRIVATE matmul CUDA::cublas)
  set_target_properties(lab2_bench PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
endif()

cmake_minimum_required(VERSION 3.20)

set(CMAKE_CUDA_ARCHITECTURES
    75
    CACHE STRING "CUDA architectures")
project(submission LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

add_library(matmul STATIC src/kernels.cu src/texture.cu)
target_include_directories(matmul PUBLIC include)
target_link_libraries(matmul PUBLIC CUDA::cublas)

add_executable(submission src/main.cu)
add_executable(benchmark src/benchmark.cu src/bank_conflicts.cu)
target_link_libraries(submission PRIVATE matmul)
target_link_libraries(benchmark PRIVATE matmul)

set_target_properties(
  matmul submission benchmark
  PROPERTIES CXX_STANDARD 17
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON)

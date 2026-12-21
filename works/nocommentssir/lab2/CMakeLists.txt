cmake_minimum_required(VERSION 3.20)
project(lab1 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

# Основная часть
add_executable(submission src/main.cu src/kernel.cu)
target_include_directories(submission PRIVATE include)
set_target_properties(submission PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

# Тесты
add_executable(benchmark tests/benchmark.cu tests/test.cu tests/timer.cu src/kernel.cu
                         tests/cublass.cu)
target_include_directories(benchmark PRIVATE include)
target_link_libraries(benchmark PRIVATE CUDA::cudart CUDA::cublas)
set_target_properties(benchmark PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

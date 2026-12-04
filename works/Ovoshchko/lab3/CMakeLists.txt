cmake_minimum_required(VERSION 3.20)

set(CMAKE_CUDA_ARCHITECTURES
    75
    CACHE STRING "CUDA architectures")
project(lab3 LANGUAGES CXX CUDA)

add_library(sobel STATIC src/device_image.cu src/kernels.cu)
target_include_directories(sobel PUBLIC include)

set(LODEPNG_BUILD_DIR "${CMAKE_CURRENT_BINARY_DIR}/lodepng")
configure_file(third_party/lodepng/lodepng.header "${LODEPNG_BUILD_DIR}/lodepng.h" COPYONLY)
configure_file(third_party/lodepng/lodepng.source "${LODEPNG_BUILD_DIR}/lodepng.cpp" COPYONLY)

add_library(image_io STATIC src/image.cpp "${LODEPNG_BUILD_DIR}/lodepng.cpp")
target_include_directories(
  image_io
  PUBLIC include
  PRIVATE "${LODEPNG_BUILD_DIR}")
target_compile_features(image_io PRIVATE cxx_std_17)

add_executable(submission src/main.cu)
target_link_libraries(submission PRIVATE sobel image_io)

add_executable(benchmark src/benchmark.cu)
target_link_libraries(benchmark PRIVATE sobel image_io)

set_target_properties(
  sobel submission benchmark
  PROPERTIES CXX_STANDARD 17
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON)

target_compile_options(sobel PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

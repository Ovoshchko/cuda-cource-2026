cmake_minimum_required(VERSION 3.20)
project(lab3 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

add_executable(submission src/main.cu src/lodepng_wrapper.cpp)

target_include_directories(submission PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party")

target_link_libraries(submission PRIVATE CUDA::cudart)

target_compile_features(submission PRIVATE cxx_std_17)

set_target_properties(
  submission
  PROPERTIES CXX_STANDARD 17
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 17
             CUDA_STANDARD_REQUIRED ON)

target_compile_options(submission PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

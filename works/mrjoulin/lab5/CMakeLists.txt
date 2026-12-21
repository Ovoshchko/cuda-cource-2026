cmake_minimum_required(VERSION 3.20)

# Quadro RTX 6000 (Turing, compute capability 7.5). Override with -DCMAKE_CUDA_ARCHITECTURES=...
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

project(lab5 LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

# cuDNN usually sits next to the CUDA Toolkit or in the system paths; CUDNN_ROOT points elsewhere.
set(CUDNN_HINTS ${CUDAToolkit_INCLUDE_DIRS} ${CUDAToolkit_LIBRARY_DIR} ${CUDAToolkit_BIN_DIR}/..
                $ENV{CUDNN_ROOT} $ENV{CUDA_HOME})
find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS ${CUDNN_HINTS}
  PATH_SUFFIXES include)
find_library(
  CUDNN_LIBRARY cudnn
  HINTS ${CUDNN_HINTS}
  PATH_SUFFIXES lib lib64)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "cuDNN not found, set CUDNN_ROOT to its install prefix")
endif()

# Network, own kernels, training loop, CLI and file I/O, shared by all executables. -lineinfo lets
# Nsight Compute map counters to source lines and does not change the generated code.
add_library(
  lab5_core STATIC
  src/kernels/batch.cu
  src/kernels/cnn.cu
  src/kernels/conv.cu
  src/kernels/layer_norm.cu
  src/kernels/reduce.cu
  src/kernels/scan.cu
  src/kernels/softmax.cu
  src/modes/eval.cu
  src/modes/train.cu
  src/utils/args.cpp
  src/utils/cuda_utils.cpp
  src/utils/data_io.cpp
  src/utils/run_helpers.cpp)
target_include_directories(lab5_core PUBLIC include ${CUDNN_INCLUDE_DIR})
target_link_libraries(lab5_core PUBLIC CUDA::cudart CUDA::cublas ${CUDNN_LIBRARY})
target_compile_options(lab5_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
set_target_properties(lab5_core PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

# Graded CLI: build/submission
add_executable(submission src/main.cu)
target_link_libraries(submission PRIVATE lab5_core)
set_target_properties(submission PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)

# Measurements and checks for the report (not needed for grading)
foreach(tool bench gradcheck scan_check)
  if(tool STREQUAL "bench")
    add_executable(${tool} src/${tool}.cu)
  else()
    add_executable(${tool} tests/${tool}.cu)
  endif()
  target_link_libraries(${tool} PRIVATE lab5_core)
  set_target_properties(${tool} PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17)
endforeach()

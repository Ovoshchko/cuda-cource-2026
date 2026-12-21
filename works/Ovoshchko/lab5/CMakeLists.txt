cmake_minimum_required(VERSION 3.20)
project(lab5 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(APPLE)
  # The entry point currently contains only host code.
  set_source_files_properties(src/app/main.cu PROPERTIES LANGUAGE CXX)
else()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CUDNN_HINTS "${CUDNN_ROOT}" "$ENV{CUDNN_ROOT}" "$ENV{CONDA_PREFIX}")
  find_path(
    CUDNN_INCLUDE_DIR cudnn.h
    HINTS ${CUDNN_HINTS} ${CUDAToolkit_INCLUDE_DIRS}
    PATH_SUFFIXES include)
  find_library(
    CUDNN_LIBRARY cudnn
    HINTS ${CUDNN_HINTS} "${CUDAToolkit_LIBRARY_DIR}"
    PATH_SUFFIXES lib lib64)
  if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
    message(FATAL_ERROR "cuDNN not found. Set -DCUDNN_ROOT to its installation directory.")
  endif()
  add_library(
    lab5_cuda STATIC
    src/kernels/preprocess.cu src/kernels/layernorm.cu src/kernels/softmax_cross_entropy.cu
    src/kernels/scan_compaction.cu src/model/alexnet.cu)
  option(LAB5_REUSE_WORKSPACE "Reuse convolution workspace for LayerNorm gradients" ON)
  if(NOT LAB5_REUSE_WORKSPACE)
    target_compile_definitions(lab5_cuda PRIVATE LAB5_BASELINE_ALLOCATIONS)
  endif()
  target_include_directories(
    lab5_cuda
    PUBLIC include
    PRIVATE "${CUDNN_INCLUDE_DIR}")
  target_link_libraries(
    lab5_cuda
    PUBLIC CUDA::cudart
    PRIVATE CUDA::cublas "${CUDNN_LIBRARY}")
endif()

add_executable(submission src/app/main.cu src/app/evaluation.cpp src/io/cifar100.cpp
                          src/io/checkpoint.cpp src/io/output.cpp)
target_include_directories(submission PRIVATE include)
if(TARGET lab5_cuda)
  target_sources(submission PRIVATE src/app/application.cu)
  target_compile_definitions(submission PRIVATE LAB5_WITH_CUDA)
  target_link_libraries(submission PRIVATE lab5_cuda)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 QUIET COMPONENTS Interpreter)
  if(Python3_Interpreter_FOUND)
    add_test(NAME lab5_cli
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_cli.py
                     $<TARGET_FILE:submission>)
  endif()
  if(TARGET lab5_cuda)
    foreach(check ops_check scan_check model_check)
      add_executable(${check} tests/${check}.cu)
      target_link_libraries(${check} PRIVATE lab5_cuda)
    endforeach()
    target_sources(model_check PRIVATE src/io/checkpoint.cpp src/io/cifar100.cpp)
    add_test(NAME lab5_scan COMMAND scan_check)
    add_test(NAME lab5_model COMMAND model_check)
    if(Python3_Interpreter_FOUND)
      add_test(NAME lab5_ops
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/check_ops.py
                       $<TARGET_FILE:ops_check>)
      set_tests_properties(lab5_ops PROPERTIES SKIP_RETURN_CODE 77)
    endif()
  endif()
endif()

cmake_minimum_required(VERSION 3.20)
project(lab4 LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit REQUIRED)

find_path(
  CUDNN_INCLUDE_DIR cudnn.h
  HINTS ${CUDNN_ROOT} "$ENV{CUDNN_ROOT}" "$ENV{CONDA_PREFIX}" ${CUDAToolkit_INCLUDE_DIRS}
  PATH_SUFFIXES include include/12 include/13)
find_library(
  CUDNN_LIBRARY cudnn
  HINTS ${CUDNN_ROOT} "$ENV{CUDNN_ROOT}" "$ENV{CONDA_PREFIX}" ${CUDAToolkit_LIBRARY_DIR}
  PATH_SUFFIXES lib lib64 lib/x64 lib/12 lib/13)
if(NOT CUDNN_INCLUDE_DIR OR NOT CUDNN_LIBRARY)
  message(FATAL_ERROR "cuDNN not found. Set -DCUDNN_ROOT to its installation directory.")
endif()

add_library(lab4_core STATIC src/model.cu src/loss.cu src/kernels.cu src/utils.cu)
target_include_directories(lab4_core PUBLIC include)
target_include_directories(lab4_core SYSTEM PUBLIC "${CUDNN_INCLUDE_DIR}")
target_link_libraries(lab4_core PUBLIC CUDA::cudart CUDA::cublas "${CUDNN_LIBRARY}")
target_compile_options(lab4_core PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

add_executable(submission src/main.cu)
add_executable(submission_baseline EXCLUDE_FROM_ALL src/main.cu)
target_compile_definitions(submission PRIVATE LAB4_SPLIT_SGD=0)
target_compile_definitions(submission_baseline PRIVATE LAB4_SPLIT_SGD=1)
add_executable(check_mlp EXCLUDE_FROM_ALL tests/validation.cu)
foreach(target submission submission_baseline check_mlp)
  target_link_libraries(${target} PRIVATE lab4_core)
endforeach()

option(LAB4_NVTX "Annotate training stages for Nsight Systems" OFF)
if(LAB4_NVTX)
  find_path(
    NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h
    HINTS ${NVTX_ROOT} "$ENV{NVTX_ROOT}" ${CUDAToolkit_INCLUDE_DIRS}
    PATH_SUFFIXES include)
  if(NOT NVTX_INCLUDE_DIR)
    message(FATAL_ERROR "NVTX 3 not found. Set -DNVTX_ROOT to its installation directory.")
  endif()
  target_include_directories(lab4_core SYSTEM PRIVATE "${NVTX_INCLUDE_DIR}")
  target_link_libraries(lab4_core PRIVATE ${CMAKE_DL_LIBS})
  target_compile_definitions(lab4_core PRIVATE LAB4_NVTX)
endif()

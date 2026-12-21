#ifndef KERNEL_H
#define KERNEL_H

#include <cuda_runtime.h>

#include <iostream>

void Check(cudaError_t err);

__global__ void MatMulNaive(float *a, float *b, float *c, int m, int k, int n);

template <int DIM>
__global__ void MatMulTiled(float *a, float *b, float *c, int m, int k, int n);

template <int DIM, int PADD>
__global__ void MatMulTiledConflicted(float *a, float *b, float *c, int m,
                                      int k, int n);

#endif  // KERNEL_H
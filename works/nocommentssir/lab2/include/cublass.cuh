#ifndef CUBLASS_H
#define CUBLASS_H

#include <cstdio>

#include "cublas_v2.h"

void Check(cublasStatus_t status);

void CublassGemm(cublasHandle_t handle, const float *a, const float *b,
                 float *c, int m, int k, int n);

void CublassGemm(cublasHandle_t handle, const double *a, const double *b,
                 double *c, int m, int k, int n);

#endif  // CUBLASS_H
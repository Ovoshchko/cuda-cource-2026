#include "cublass.cuh"

void Check(cublasStatus_t status) {
  if (status == CUBLAS_STATUS_SUCCESS) return;

  std::fprintf(stderr, "cuBLAS error: %d\n", static_cast<int>(status));
  std::exit(EXIT_FAILURE);
}

void CublassGemm(cublasHandle_t handle, const float* a, const float* b,
                 float* c, int m, int k, int n) {
  float alpha = 1.0f;
  float beta = 0.0f;
  Check(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b, n, a,
                    k, &beta, c, n));
}

void CublassGemm(cublasHandle_t handle, const double* a, const double* b,
                 double* c, int m, int k, int n) {
  double alpha = 1.0;
  double beta = 0.0;

  Check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, b, n, a,
                    k, &beta, c, n));
}
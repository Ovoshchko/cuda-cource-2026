
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

#include "cublass.cuh"
#include "kernel.cuh"
#include "test.cuh"
#include "timer.cuh"

constexpr int k_block_x = 32;
constexpr int k_block_y = 8;
constexpr int warmup_iters = 5;
constexpr int measure_iters = 10;

enum KernelMode { NAIVE, TILED_16, TILED_32, CUBLAS, CONFLICTED, PADDED };

enum TileSize { DIM_16 = 16, DIM_32 = 32 };

struct PerformanceResult {
  float kernel = 0.0f;
  double gflops = 0.0;
};

struct TestCase {
  int m;
  int k;
  int n;
};

void ExecuteNaive(float* a, float* b, float* c, int m, int k, int n) {
  dim3 block(k_block_x, k_block_y);
  dim3 grid((n + block.x - 1) / block.x, (m + block.y - 1) / block.y);

  MatMulNaive<<<grid, block>>>(a, b, c, m, k, n);

  Check(cudaGetLastError());
}

template <int DIM>
void ExecuteTiledKernel(float* a, float* b, float* c, int m, int k, int n) {
  dim3 block(DIM, DIM);
  dim3 grid((n + DIM - 1) / DIM, (m + DIM - 1) / DIM);

  MatMulTiled<DIM><<<grid, block>>>(a, b, c, m, k, n);

  Check(cudaGetLastError());
}

template <int DIM, int PADD>
void ExecuteTiledConflicted(float* a, float* b, float* c, int m, int k, int n) {
  dim3 block(DIM, DIM);
  dim3 grid((n + DIM - 1) / DIM, (m + DIM - 1) / DIM);

  MatMulTiledConflicted<DIM, PADD><<<grid, block>>>(a, b, c, m, k, n);

  Check(cudaGetLastError());
}

void ExecuteTiled(float* a, float* b, float* c, int m, int k, int n,
                  int tile_size) {
  if (tile_size == DIM_16) {
    ExecuteTiledKernel<DIM_16>(a, b, c, m, k, n);
  } else if (tile_size == DIM_32) {
    ExecuteTiledKernel<DIM_32>(a, b, c, m, k, n);
  } else {
    std::cerr << "Unsupported tile size: " << tile_size << '\n';
    std::exit(EXIT_FAILURE);
  }
}

void ExecuteKernel(KernelMode mode, cublasHandle_t handle, float* d_a,
                   float* d_b, float* d_c, int m, int k, int n) {
  switch (mode) {
    case NAIVE:
      ExecuteNaive(d_a, d_b, d_c, m, k, n);
      break;

    case TILED_16:
      ExecuteTiled(d_a, d_b, d_c, m, k, n, DIM_16);
      break;

    case TILED_32:
      ExecuteTiled(d_a, d_b, d_c, m, k, n, DIM_32);
      break;

    case CUBLAS:
      CublassGemm(handle, d_a, d_b, d_c, m, k, n);
      break;

    case CONFLICTED:
      ExecuteTiledConflicted<32, 0>(d_a, d_b, d_c, m, k, n);
      break;

    case PADDED:
      ExecuteTiledConflicted<32, 1>(d_a, d_b, d_c, m, k, n);
      break;
  }
}

double* Convert2Double(const float* data, size_t size) {
  double* result = new double[size];

  for (size_t i = 0; i < size; ++i) {
    result[i] = static_cast<double>(data[i]);
  }

  return result;
}

void MakeAbsolute(double* data, size_t size) {
  for (size_t i = 0; i < size; ++i) {
    data[i] = std::abs(data[i]);
  }
}

void GenerateReference(cublasHandle_t handle, const float* h_a,
                       const float* h_b, double* h_reference, double* h_s,
                       int m, int k, int n) {
  const size_t size_a = static_cast<size_t>(m) * k;
  const size_t size_b = static_cast<size_t>(k) * n;
  const size_t size_c = static_cast<size_t>(m) * n;

  const size_t bytes_a = size_a * sizeof(double);
  const size_t bytes_b = size_b * sizeof(double);
  const size_t bytes_c = size_c * sizeof(double);

  double* a = Convert2Double(h_a, size_a);
  double* b = Convert2Double(h_b, size_b);

  double* d_a = nullptr;
  double* d_b = nullptr;
  double* d_c = nullptr;

  Check(cudaMalloc(&d_a, bytes_a));
  Check(cudaMalloc(&d_b, bytes_b));
  Check(cudaMalloc(&d_c, bytes_c));

  Check(cudaMemcpy(d_a, a, bytes_a, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, b, bytes_b, cudaMemcpyHostToDevice));

  // FP64: C = A * B.
  CublassGemm(handle, d_a, d_b, d_c, m, k, n);

  Check(cudaDeviceSynchronize());
  Check(cudaMemcpy(h_reference, d_c, bytes_c, cudaMemcpyDeviceToHost));

  // S = abs(A) * abs(B).
  MakeAbsolute(a, size_a);
  MakeAbsolute(b, size_b);

  Check(cudaMemcpy(d_a, a, bytes_a, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, b, bytes_b, cudaMemcpyHostToDevice));

  CublassGemm(handle, d_a, d_b, d_c, m, k, n);

  Check(cudaDeviceSynchronize());
  Check(cudaMemcpy(h_s, d_c, bytes_c, cudaMemcpyDeviceToHost));

  Check(cudaFree(d_a));
  Check(cudaFree(d_b));
  Check(cudaFree(d_c));

  delete[] a;
  delete[] b;
}

bool CompareResults(const char* mode, const float* computed,
                    const double* reference, const double* s, size_t shape,
                    int k) {
  ComparisonResult result = CompareVectors(computed, reference, s, shape, k);

  std::cout << "  [" << mode << "] " << result.message << '\n';

  return result.passed;
}

bool CheckKernelResult(const char* mode, float* h_result, const float* d_c,
                       const double* h_reference, const double* h_s,
                       size_t size_c, int k) {
  Check(cudaMemcpy(h_result, d_c, size_c * sizeof(float),
                   cudaMemcpyDeviceToHost));

  return CompareResults(mode, h_result, h_reference, h_s, size_c, k);
}

bool RunSingleCorrectnessTest(int m, int k, int n, cublasHandle_t handle) {
  std::cout << "\nMatrix: " << m << "x" << k << " * " << k << "x" << n << '\n';

  const size_t size_a = static_cast<size_t>(m) * k;
  const size_t size_b = static_cast<size_t>(k) * n;
  const size_t size_c = static_cast<size_t>(m) * n;

  const size_t bytes_a = size_a * sizeof(float);
  const size_t bytes_b = size_b * sizeof(float);
  const size_t bytes_c = size_c * sizeof(float);

  float* h_a = GenerateTestData(m, k, 42);
  float* h_b = GenerateTestData(k, n, 123);

  float* h_result = new float[size_c];
  double* h_reference = new double[size_c];
  double* h_s = new double[size_c];

  float* d_a = nullptr;
  float* d_b = nullptr;
  float* d_c = nullptr;

  Check(cudaMalloc(&d_a, bytes_a));
  Check(cudaMalloc(&d_b, bytes_b));
  Check(cudaMalloc(&d_c, bytes_c));

  Check(cudaMemcpy(d_a, h_a, bytes_a, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, h_b, bytes_b, cudaMemcpyHostToDevice));

  GenerateReference(handle, h_a, h_b, h_reference, h_s, m, k, n);

  bool success = true;

  // Naive.
  Check(cudaMemset(d_c, 0xFF, bytes_c));
  ExecuteNaive(d_a, d_b, d_c, m, k, n);
  Check(cudaDeviceSynchronize());

  success &=
      CheckKernelResult("Naive", h_result, d_c, h_reference, h_s, size_c, k);

  // Tiled 16.
  Check(cudaMemset(d_c, 0xFF, bytes_c));
  ExecuteTiled(d_a, d_b, d_c, m, k, n, DIM_16);
  Check(cudaDeviceSynchronize());

  success &=
      CheckKernelResult("Tiled 16", h_result, d_c, h_reference, h_s, size_c, k);

  // Tiled 32.
  Check(cudaMemset(d_c, 0xFF, bytes_c));
  ExecuteTiled(d_a, d_b, d_c, m, k, n, DIM_32);
  Check(cudaDeviceSynchronize());

  success &=
      CheckKernelResult("Tiled 32", h_result, d_c, h_reference, h_s, size_c, k);

  Check(cudaFree(d_a));
  Check(cudaFree(d_b));
  Check(cudaFree(d_c));

  delete[] h_a;
  delete[] h_b;
  delete[] h_result;
  delete[] h_reference;
  delete[] h_s;

  return success;
}

bool RunCorrectnessTests() {
  const TestCase tests[] = {{2, 3, 2},       {16, 16, 16},    {32, 32, 32},
                            {64, 64, 64},    {127, 65, 257},  {65, 127, 63},
                            {256, 128, 512}, {512, 512, 512}, {1, 100, 1},
                            {100, 1, 100}};

  cublasHandle_t handle;

  Check(cublasCreate(&handle));
  Check(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));

  int passed = 0;
  int failed = 0;

  std::cout << "=== MATRIX MULTIPLICATION CORRECTNESS ===\n";

  for (const TestCase& test : tests) {
    bool result = RunSingleCorrectnessTest(test.m, test.k, test.n, handle);

    if (result) {
      passed++;
    } else {
      failed++;
    }
  }

  Check(cublasDestroy(handle));

  std::cout << "\n========================================\n";
  std::cout << "Passed: " << passed << " / " << passed + failed << '\n';
  std::cout << "Failed: " << failed << '\n';
  std::cout << "Overall: " << (failed == 0 ? "PASS" : "FAIL") << '\n';

  return failed == 0;
}

PerformanceResult MeasureIter(KernelMode mode, cublasHandle_t handle,
                              float* h_a, float* h_b, float* h_c, float* d_a,
                              float* d_b, float* d_c, int m, int k, int n,
                              Timer& timer) {
  const size_t size_a = static_cast<size_t>(m) * k;
  const size_t size_b = static_cast<size_t>(k) * n;
  const size_t size_c = static_cast<size_t>(m) * n;

  const size_t bytes_a = size_a * sizeof(float);
  const size_t bytes_b = size_b * sizeof(float);
  const size_t bytes_c = size_c * sizeof(float);

  PerformanceResult result;

  Check(cudaMalloc(&d_a, bytes_a));
  Check(cudaMalloc(&d_b, bytes_b));
  Check(cudaMalloc(&d_c, bytes_c));

  Check(cudaMemcpy(d_a, h_a, bytes_a, cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, h_b, bytes_b, cudaMemcpyHostToDevice));

  timer.StartTimer();
  ExecuteKernel(mode, handle, d_a, d_b, d_c, m, k, n);
  result.kernel = timer.StopTimer();
  Check(cudaMemcpy(h_c, d_c, bytes_c, cudaMemcpyDeviceToHost));
  return result;
}

PerformanceResult MeasureKer(KernelMode mode, cublasHandle_t handle, float* h_a,
                             float* h_b, float* h_c, float* d_a, float* d_b,
                             float* d_c, int m, int k, int n) {
  Timer timer;
  PerformanceResult result;

  // Прогрев
  for (int i = 0; i < warmup_iters; i++) {
    MeasureIter(mode, handle, h_a, h_b, h_c, d_a, d_b, d_c, m, k, n, timer);
  }

  for (int i = 0; i < measure_iters; i++) {
    PerformanceResult out =
        MeasureIter(mode, handle, h_a, h_b, h_c, d_a, d_b, d_c, m, k, n, timer);
    result.kernel += out.kernel;
  }

  result.kernel /= measure_iters;
  if (result.kernel > 0.0f) {
    result.gflops = 2.0 * m * k * n / (result.kernel * 1e6);
  }
  return result;
}

float MeasureBankConflict(KernelMode mode, cublasHandle_t handle, float* d_a,
                          float* d_b, float* d_c, int m, int k, int n) {
  Timer timer;

  for (int i = 0; i < warmup_iters; i++) {
    ExecuteKernel(mode, handle, d_a, d_b, d_c, m, k, n);
  }

  Check(cudaDeviceSynchronize());

  timer.StartTimer();

  for (int i = 0; i < measure_iters; i++) {
    ExecuteKernel(mode, handle, d_a, d_b, d_c, m, k, n);
  }

  return timer.StopTimer() / measure_iters;
}

void RunSinglePerformanceTest(int m, int k, int n, cublasHandle_t handle) {
  std::cout << "\nMatrix: " << m << "x" << k << " * " << k << "x" << n << '\n';

  const size_t size_a = static_cast<size_t>(m) * k;
  const size_t size_b = static_cast<size_t>(k) * n;
  const size_t size_c = static_cast<size_t>(m) * n;

  float* h_a = GenerateTestData(m, k, 42);
  float* h_b = GenerateTestData(k, n, 123);
  float* h_c = new float[size_c];

  float* d_a = nullptr;
  float* d_b = nullptr;
  float* d_c = nullptr;

  Check(cudaMalloc(&d_a, size_a * sizeof(float)));
  Check(cudaMalloc(&d_b, size_b * sizeof(float)));
  Check(cudaMalloc(&d_c, size_c * sizeof(float)));

  const KernelMode modes[] = {NAIVE, TILED_16, TILED_32, CUBLAS};

  const char* names[] = {"NAIVE", "TILED_16", "TILED_32", "CUBLAS"};

  float naive_time = 0.0f;

  for (int i = 0; i < 4; ++i) {
    PerformanceResult result =
        MeasureKer(modes[i], handle, h_a, h_b, h_c, d_a, d_b, d_c, m, k, n);

    if (modes[i] == NAIVE) {
      naive_time = result.kernel;
    }

    std::cout << "Mode: " << names[i] << "\n"
              << "Kernel time: " << result.kernel << "\n"
              << "GFLOPs: " << result.gflops << "\n";
  }

  Check(cudaFree(d_a));
  Check(cudaFree(d_b));
  Check(cudaFree(d_c));

  delete[] h_a;
  delete[] h_b;
  delete[] h_c;
}

void RunSingleBankConflictTest(int m, int k, int n, cublasHandle_t handle) {
  std::cout << "\nMatrix: " << m << "x" << k << " * " << k << "x" << n << '\n';

  const size_t size_a = static_cast<size_t>(m) * k;
  const size_t size_b = static_cast<size_t>(k) * n;
  const size_t size_c = static_cast<size_t>(m) * n;

  float* h_a = GenerateTestData(m, k, 42);
  float* h_b = GenerateTestData(k, n, 123);

  float* d_a = nullptr;
  float* d_b = nullptr;
  float* d_c = nullptr;

  Check(cudaMalloc(&d_a, size_a * sizeof(float)));
  Check(cudaMalloc(&d_b, size_b * sizeof(float)));
  Check(cudaMalloc(&d_c, size_c * sizeof(float)));

  Check(cudaMemcpy(d_a, h_a, size_a * sizeof(float), cudaMemcpyHostToDevice));
  Check(cudaMemcpy(d_b, h_b, size_b * sizeof(float), cudaMemcpyHostToDevice));

  const KernelMode modes[] = {TILED_32, CONFLICTED, PADDED};

  const char* names[] = {"Tiled 32", "Conflicted 32", "Padded 32"};

  float times[3] = {};

  for (int i = 0; i < 3; i++) {
    times[i] = MeasureBankConflict(modes[i], handle, d_a, d_b, d_c, m, k, n);

    std::cout << "Mode: " << names[i] << '\n';
    std::cout << "Kernel time: " << times[i] << " ms\n";
  }

  if (times[0] > 0 && times[1] > 0 && times[2] > 0) {
    std::cout << "Conflict slowdown: " << times[1] / times[0] << "x\n";

    std::cout << "Padding speedup: " << times[1] / times[2] << "x\n";

    std::cout << "Padded / Original: " << times[2] / times[0] << "x\n";
  }

  Check(cudaFree(d_a));
  Check(cudaFree(d_b));
  Check(cudaFree(d_c));

  delete[] h_a;
  delete[] h_b;
}

void RunPerformanceTests() {
  const TestCase tests[] = {{256, 256, 256},    {512, 512, 512},
                            {1024, 1024, 1024}, {2048, 2048, 2048},
                            {511, 1021, 254},   {1023, 251, 2049}};

  cublasHandle_t handle;
  Check(cublasCreate(&handle));

  Check(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));

  std::cout << "\n=== PERFORMANCE TESTS ===\n";
  std::cout << "Warmup iterations: " << warmup_iters << '\n';
  std::cout << "Measure iterations: " << measure_iters << '\n';

  for (const TestCase& test : tests) {
    RunSinglePerformanceTest(test.m, test.k, test.n, handle);
  }

  Check(cublasDestroy(handle));
}

void RunBankConflictTests() {
  struct TestCase {
    int m;
    int k;
    int n;
  };

  const TestCase tests[] = {{127, 65, 257},
                            {256, 256, 256},
                            {512, 512, 512},
                            {1024, 1024, 1024},
                            {2048, 2048, 2048}};

  cublasHandle_t handle;
  Check(cublasCreate(&handle));

  std::cout << "\n=== BANK CONFLICT TESTS ===\n";

  for (const TestCase& test : tests) {
    RunSingleBankConflictTest(test.m, test.k, test.n, handle);
  }

  Check(cublasDestroy(handle));
}

template <typename Kernel>
void PrintKernelAttributes(const char* name, Kernel kernel) {
  cudaFuncAttributes attr{};

  Check(cudaFuncGetAttributes(&attr, kernel));

  std::cout << "\nKernel: " << name << '\n';
  std::cout << "Registers per thread: " << attr.numRegs << '\n';
  std::cout << "Shared memory per block: " << attr.sharedSizeBytes
            << " bytes\n";
  std::cout << "Local memory per thread: " << attr.localSizeBytes << " bytes\n";
}

void PrintKernelResources() {
  std::cout << "\n=== KERNEL RESOURCES ===\n";

  PrintKernelAttributes("NAIVE", MatMulNaive);
  PrintKernelAttributes("TILED_16", MatMulTiled<16>);
  PrintKernelAttributes("TILED_32", MatMulTiled<32>);
  PrintKernelAttributes("CONFLICTED", MatMulTiledConflicted<32, 0>);
  PrintKernelAttributes("PADDED", MatMulTiledConflicted<32, 1>);
}

int main() {
  PrintKernelResources();
  RunCorrectnessTests();
  RunPerformanceTests();
  RunBankConflictTests();

  return EXIT_SUCCESS;
}

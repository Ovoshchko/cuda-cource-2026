#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "benchmark.h"
#include "kernels.h"

namespace {

void CheckBlas(cublasStatus_t status, const char* operation) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(operation) + ": cuBLAS status " +
                             std::to_string(static_cast<int>(status)));
  }
}

class BlasHandle {
 public:
  BlasHandle() { CheckBlas(cublasCreate(&handle_), "cublasCreate"); }
  ~BlasHandle() { cublasDestroy(handle_); }
  BlasHandle(const BlasHandle&) = delete;
  BlasHandle& operator=(const BlasHandle&) = delete;
  cublasHandle_t Get() const { return handle_; }

 private:
  cublasHandle_t handle_;
};

void LaunchBlas(cublasHandle_t handle, const float* a, const float* b, float* c,
                Shape shape) {
  const float alpha = 1.0f;
  const float beta = 0.0f;
  // Row-major C is the same buffer as column-major C^T = B^T A^T.
  CheckBlas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, shape.n, shape.m,
                         shape.k, &alpha, b, CUDA_R_32F, shape.n, a, CUDA_R_32F,
                         shape.k, &beta, c, CUDA_R_32F, shape.n,
                         CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT),
            "cublasGemmEx");
}

std::vector<float> MakeMatrix(std::size_t count, std::mt19937& generator) {
  std::vector<float> data(count);
  std::uniform_int_distribution<int> value(-4, 4);
  for (float& element : data) {
    element = static_cast<float>(value(generator));
  }
  return data;
}

void FillAndUpload(const DeviceBuffer& gpu, std::size_t count,
                   std::mt19937& generator) {
  const auto data = MakeMatrix(count, generator);
  gpu.Upload(data.data());
}

void PrintGemmRow(Shape shape, const char* name, float ms,
                  const char* tile_name, const cudaFuncAttributes* attrs) {
  const double gflops = 2.0 * shape.m * shape.k * shape.n / (ms * 1e6);
  std::cout << "| " << shape.m << 'x' << shape.k << 'x' << shape.n << " | "
            << name << " | " << tile_name << " | " << ms << " | " << gflops
            << " | ";
  if (attrs) {
    std::cout << attrs->sharedSizeBytes << " | " << attrs->numRegs << " |\n";
  } else {
    std::cout << "— | — |\n";
  }
}

void BenchmarkOwn(const DeviceBuffer& a, const DeviceBuffer& b,
                  const DeviceBuffer& c, Shape shape, Mode mode, int tile) {
  const auto attributes = MatmulAttributes(mode, tile);
  const auto name = mode == Mode::naive ? "naive" : "tiled";
  const float ms = Measure(
      [&] { LaunchMatmul(a.Data(), b.Data(), c.Data(), shape, mode, tile); });
  const std::string tile_name = std::to_string(tile);
  PrintGemmRow(shape, name, ms, tile_name.c_str(), &attributes);
}

void CheckBlasLayout(const DeviceBuffer& a, const DeviceBuffer& b,
                     const DeviceBuffer& c, Shape shape, cublasHandle_t handle,
                     std::size_t count) {
  std::vector<float> own(count);
  std::vector<float> reference(count);
  LaunchMatmul(a.Data(), b.Data(), c.Data(), shape, Mode::tiled, 16);
  c.Download(own.data());
  LaunchBlas(handle, a.Data(), b.Data(), c.Data(), shape);
  c.Download(reference.data());
  // Small integer inputs make all partial sums exact at these sizes.
  if (own != reference) {
    throw std::runtime_error(
        "tiled and cuBLAS results differ on integer inputs");
  }
}

void BenchmarkShape(Shape shape, cublasHandle_t handle) {
  const auto a_count = static_cast<std::size_t>(shape.m) * shape.k;
  const auto b_count = static_cast<std::size_t>(shape.k) * shape.n;
  const auto c_count = static_cast<std::size_t>(shape.m) * shape.n;
  const DeviceBuffer a(a_count);
  const DeviceBuffer b(b_count);
  const DeviceBuffer c(c_count);
  std::mt19937 generator(2026);
  FillAndUpload(a, a_count, generator);
  FillAndUpload(b, b_count, generator);
  CheckBlasLayout(a, b, c, shape, handle, c_count);

  for (int tile : {8, 16, 32}) {
    BenchmarkOwn(a, b, c, shape, Mode::naive, tile);
    BenchmarkOwn(a, b, c, shape, Mode::tiled, tile);
  }
  const float ms =
      Measure([&] { LaunchBlas(handle, a.Data(), b.Data(), c.Data(), shape); });
  PrintGemmRow(shape, "cuBLAS FP32", ms, "—", nullptr);
}

void RunBenchmarks() {
  const BlasHandle handle;
  int version = 0;
  CheckBlas(cublasGetVersion(handle.Get(), &version), "cublasGetVersion");
  std::cout << "cuBLAS version: " << version
            << ", compute: CUBLAS_COMPUTE_32F_PEDANTIC\n\n"
            << std::fixed << std::setprecision(6)
            << "| MxKxN | Режим | Блок | Время, мс | GFLOP/s | Shared, байт | "
               "Регистров/поток |\n"
            << "| --- | --- | --- | --- | --- | --- | --- |\n";
  BenchmarkShape({127, 65, 257}, handle.Get());
  BenchmarkShape({256, 256, 256}, handle.Get());
  BenchmarkShape({1024, 1024, 1024}, handle.Get());
  RunBankExperiment();
}

using Clock = std::chrono::steady_clock;
using TransferTimes = std::array<double, 4>;

struct TransferBuffers {
  TransferBuffers(std::size_t count, std::mt19937& generator)
      : host_a(MakeMatrix(count, generator)),
        host_b(MakeMatrix(count, generator)),
        host_c(count),
        a(count),
        b(count),
        c(count) {}

  std::vector<float> host_a;
  std::vector<float> host_b;
  std::vector<float> host_c;
  DeviceBuffer a;
  DeviceBuffer b;
  DeviceBuffer c;
};

double Milliseconds(Clock::time_point start, Clock::time_point finish) {
  return std::chrono::duration<double, std::milli>(finish - start).count();
}

template <typename Operation>
TransferTimes TransferCycle(TransferBuffers& buffers, Operation operation) {
  const auto start = Clock::now();
  buffers.a.Upload(buffers.host_a.data());
  buffers.b.Upload(buffers.host_b.data());
  CheckCuda(cudaDeviceSynchronize(), "H2D completion");
  const auto after_upload = Clock::now();
  operation();
  CheckCuda(cudaDeviceSynchronize(), "GEMM completion");
  const auto after_gemm = Clock::now();
  buffers.c.Download(buffers.host_c.data());
  const auto finish = Clock::now();
  return {Milliseconds(start, after_upload),
          Milliseconds(after_upload, after_gemm),
          Milliseconds(after_gemm, finish), Milliseconds(start, finish)};
}

template <typename Operation>
void PrintTransferRow(const char* mode, TransferBuffers& buffers,
                      Operation operation) {
  constexpr int warmups = 3;
  constexpr int repeats = 15;
  for (int i = 0; i < warmups; ++i) {
    TransferCycle(buffers, operation);
  }
  std::array<TransferTimes, repeats> samples;
  for (auto& sample : samples) {
    sample = TransferCycle(buffers, operation);
  }
  std::cout << "| " << mode << " |";
  for (std::size_t stage = 0; stage < samples.front().size(); ++stage) {
    std::array<double, repeats> times;
    for (int i = 0; i < repeats; ++i) {
      times[i] = samples[i][stage];
    }
    std::sort(times.begin(), times.end());
    std::cout << ' ' << times[repeats / 2] << " |";
  }
  std::cout << '\n';
}

void RunTransferBenchmark() {
  constexpr int width = 1024;
  constexpr int tile = 32;
  const Shape shape{width, width, width};
  std::mt19937 generator(2026);
  TransferBuffers buffers(static_cast<std::size_t>(width) * width, generator);
  const BlasHandle handle;

  std::cout
      << std::fixed << std::setprecision(6)
      << "Transfers: 1024x1024x1024, CUDA block 32x32\n\n"
      << "| Режим | H2D, мс | GEMM с ожиданием, мс | D2H, мс | Цикл, мс |\n"
      << "| --- | --- | --- | --- | --- |\n";
  for (Mode mode : {Mode::naive, Mode::tiled}) {
    PrintTransferRow(mode == Mode::naive ? "naive" : "tiled", buffers, [&] {
      LaunchMatmul(buffers.a.Data(), buffers.b.Data(), buffers.c.Data(), shape,
                   mode, tile);
    });
  }
  PrintTransferRow("cuBLAS FP32", buffers, [&] {
    LaunchBlas(handle.Get(), buffers.a.Data(), buffers.b.Data(),
               buffers.c.Data(), shape);
  });
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 1) {
      RunBenchmarks();
    } else if (argc == 2 && std::string_view(argv[1]) == "--transfers") {
      RunTransferBenchmark();
    } else {
      std::cerr << "Usage: lab2_bench [--transfers]\n";
      return 2;
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

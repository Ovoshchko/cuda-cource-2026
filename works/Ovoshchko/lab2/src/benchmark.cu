#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "bank_conflicts.h"
#include "cuda_buffer.h"
#include "cuda_check.h"
#include "kernels.h"
#include "matrix_shape.h"
#include "texture.h"

namespace {

constexpr unsigned int kSeed = 2026;
constexpr std::size_t kWarmups = 5;
constexpr std::size_t kRepeats = 21;
constexpr double kTargetBatchMs = 10.0;
constexpr std::size_t kMaxBatch = 1024;
constexpr std::array kBlockSides{8u, kDefaultBlockSide, 32u};
constexpr unsigned int kBankTestBlocks = 256;
constexpr std::size_t kBankTestOutputs = kBankTestBlocks * bank_test_lanes;

using Event = std::unique_ptr<std::remove_pointer_t<cudaEvent_t>,
                              decltype(&cudaEventDestroy)>;
using BlasHandle = std::unique_ptr<std::remove_pointer_t<cublasHandle_t>,
                                   decltype(&cublasDestroy)>;

struct Options {
  std::vector<MatrixShape> shapes;
  std::vector<MatmulMode> modes{
      MatmulMode::kBased,        MatmulMode::kTiling,
      MatmulMode::kTilingPadded, MatmulMode::kRegisterBased,
      MatmulMode::kTexture,      MatmulMode::kLibrary};
  bool check = false;
};

struct Buffers {
  std::size_t a_count;
  std::size_t b_count;
  std::size_t c_count;
  HostBuffer a;
  HostBuffer b;
  HostBuffer c;
  DeviceBuffer d_a;
  DeviceBuffer d_b;
  DeviceBuffer d_c;
};

struct CycleEvents {
  Event start;
  Event after_h2d;
  Event after_kernel;
  Event after_d2h;
};

struct CycleSample {
  float h2d;
  float d2h;
  float total;
};

struct SampleStats {
  double median;
  double iqr_percent;
};

struct Timing {
  double h2d;
  double d2h;
  SampleStats kernel;
  SampleStats total;
  std::size_t batch;
};

std::size_t ParseDimension(std::string_view text) {
  const auto value = ParsePositiveDimension(text);
  if (value == 0 ||
      value > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("Expected a positive matrix dimension: " +
                                std::string(text));
  }
  return value;
}

MatrixShape ParseShape(std::string_view text) {
  const auto first = text.find('x');
  if (first == std::string_view::npos) {
    const auto size = ParseDimension(text);
    return {size, size, size};
  }
  const auto second = text.find('x', first + 1);
  if (second == std::string_view::npos) {
    throw std::invalid_argument("Expected a shape S or MxKxN: " +
                                std::string(text));
  }
  const auto m = ParseDimension(text.substr(0, first));
  const auto k = ParseDimension(text.substr(first + 1, second - first - 1));
  const auto n = ParseDimension(text.substr(second + 1));
  return {m, k, n};
}

Options ParseOptions(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--check") {
      options.check = true;
    } else if (arg == "--mode") {
      options.modes = {ParseMatmulMode(++i < argc ? argv[i] : "")};
    } else if (arg.substr(0, 2) == "--") {
      throw std::invalid_argument("Unknown argument: " + std::string(arg));
    } else {
      options.shapes.push_back(ParseShape(arg));
    }
  }
  if (options.check && options.modes.size() == 1 &&
      options.modes.front() == MatmulMode::kLibrary) {
    throw std::invalid_argument("--check compares a CUDA mode with cuBLAS");
  }
  if (options.shapes.empty()) {
    options.shapes =
        options.check
            ? std::vector<MatrixShape>{{1, 1, 1}, {2, 3, 2}, {127, 65, 257}}
            : std::vector<MatrixShape>{
                  {512, 512, 512}, {127, 65, 257}, {2048, 2048, 2048}};
  }
  return options;
}

Buffers AllocateBuffers(const MatrixShape &shape) {
  const auto a_count = MatrixElementCount(shape.m, shape.k);
  const auto b_count = MatrixElementCount(shape.k, shape.n);
  const auto c_count = MatrixElementCount(shape.m, shape.n);
  return {a_count,
          b_count,
          c_count,
          AllocateHost(a_count * sizeof(float)),
          AllocateHost(b_count * sizeof(float)),
          AllocateHost(c_count * sizeof(float)),
          AllocateDevice(a_count * sizeof(float)),
          AllocateDevice(b_count * sizeof(float)),
          AllocateDevice(c_count * sizeof(float))};
}

void FillInputs(const MatrixShape &shape, const Buffers &buffers, bool check) {
  std::mt19937 random(kSeed);
  if (check) {
    std::uniform_int_distribution<int> entries(-1, 1);
    constexpr std::size_t kExactLimit = std::size_t{1}
                                        << std::numeric_limits<float>::digits;
    for (std::size_t i = 0; i < buffers.a_count; ++i) {
      buffers.a.get()[i] =
          i % shape.k < kExactLimit ? static_cast<float>(entries(random)) : 0;
    }
    std::generate_n(buffers.b.get(), buffers.b_count,
                    [&] { return static_cast<float>(entries(random)); });
  } else {
    std::uniform_real_distribution<float> entries(-1.0f, 1.0f);
    std::generate_n(buffers.a.get(), buffers.a_count,
                    [&] { return entries(random); });
    std::generate_n(buffers.b.get(), buffers.b_count,
                    [&] { return entries(random); });
  }
}

BlasHandle CreateBlas() {
  cublasHandle_t raw = nullptr;
  CUBLAS_CHECK(cublasCreate(&raw));
  BlasHandle handle(raw, cublasDestroy);
  CUBLAS_CHECK(cublasSetMathMode(handle.get(), CUBLAS_PEDANTIC_MATH));
  return handle;
}

Event CreateEvent() {
  cudaEvent_t event = nullptr;
  CUDA_CHECK(cudaEventCreate(&event));
  return Event(event, cudaEventDestroy);
}

float ElapsedMs(cudaEvent_t start, cudaEvent_t end) {
  float elapsed = 0;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, end));
  return elapsed;
}

void Upload(const Buffers &buffers) {
  CUDA_CHECK(cudaMemcpyAsync(buffers.d_a.get(), buffers.a.get(),
                             buffers.a_count * sizeof(float),
                             cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpyAsync(buffers.d_b.get(), buffers.b.get(),
                             buffers.b_count * sizeof(float),
                             cudaMemcpyHostToDevice));
}

void Download(const Buffers &buffers) {
  CUDA_CHECK(cudaMemcpyAsync(buffers.c.get(), buffers.d_c.get(),
                             buffers.c_count * sizeof(float),
                             cudaMemcpyDeviceToHost));
}

SampleStats Summarize(std::array<double, kRepeats> &samples) {
  std::sort(samples.begin(), samples.end());
  const double median = samples[kRepeats / 2];
  const double iqr = samples[3 * kRepeats / 4] - samples[kRepeats / 4];
  return {median, median > 0.0 ? 100.0 * iqr / median : 0.0};
}

std::array<SampleStats, 2> MeasureBankLayouts(float *output) {
  const auto start = CreateEvent();
  const auto stop = CreateEvent();
  std::array<std::array<double, kRepeats>, 2> samples{};
  for (std::size_t pass = 0; pass < kWarmups + kRepeats; ++pass) {
    for (std::size_t offset = 0; offset < samples.size(); ++offset) {
      const auto layout = (pass + offset) % samples.size();
      CUDA_CHECK(cudaEventRecord(start.get()));
      CUDA_CHECK(RunBankConflictKernel(output, kBankTestBlocks, layout != 0));
      CUDA_CHECK(cudaEventRecord(stop.get()));
      CUDA_CHECK(cudaEventSynchronize(stop.get()));
      if (pass >= kWarmups) {
        samples[layout][pass - kWarmups] = ElapsedMs(start.get(), stop.get());
      }
    }
  }
  return {Summarize(samples[0]), Summarize(samples[1])};
}

bool CheckBankLayout(float *output, bool padded) {
  std::vector<float> result(kBankTestOutputs);
  const auto bytes = result.size() * sizeof(float);
  CUDA_CHECK(cudaMemsetAsync(output, 0xff, bytes));
  CUDA_CHECK(RunBankConflictKernel(output, kBankTestBlocks, padded));
  CUDA_CHECK(cudaMemcpy(result.data(), output, bytes, cudaMemcpyDeviceToHost));
  for (std::size_t i = 0; i < result.size(); ++i) {
    const auto block = i / bank_test_lanes;
    const auto lane = i % bank_test_lanes;
    const auto row_start = block + lane * bank_test_lanes;
    const auto expected =
        bank_test_reads * (row_start + (bank_test_lanes - 1) / 2.0);
    if (result[i] != expected) {
      return false;
    }
  }
  return true;
}

int RunBankBenchmark() {
  const auto output = AllocateDevice(kBankTestOutputs * sizeof(float));
  const auto timings = MeasureBankLayouts(output.get());
  std::cout << "Bank conflicts | " << kBankTestBlocks << " blocks | "
            << bank_test_lanes << " lanes | " << bank_test_reads
            << " reads per lane\n"
            << kWarmups << " warm-ups | median of " << kRepeats
            << " CUDA-event samples per layout\n"
            << std::fixed << std::setprecision(4);
  bool passed = true;
  for (std::size_t layout = 0; layout < timings.size(); ++layout) {
    const bool correct = CheckBankLayout(output.get(), layout != 0);
    passed &= correct;
    std::cout << "stride " << bank_test_lanes + layout << " | "
              << timings[layout].median << " ms | IQR "
              << timings[layout].iqr_percent << "% | "
              << (correct ? "PASS" : "FAIL") << '\n';
  }
  if (timings[1].median > 0.0) {
    std::cout << "Stride 32 / stride 33: "
              << timings[0].median / timings[1].median << "x\n";
  }
  return passed ? 0 : 1;
}

template <typename Launch>
CycleSample MeasureCycle(const Buffers &buffers, const Launch &launch,
                         const CycleEvents &events) {
  CUDA_CHECK(cudaEventRecord(events.start.get()));
  Upload(buffers);
  CUDA_CHECK(cudaEventRecord(events.after_h2d.get()));
  launch();
  CUDA_CHECK(cudaEventRecord(events.after_kernel.get()));
  Download(buffers);
  CUDA_CHECK(cudaEventRecord(events.after_d2h.get()));
  CUDA_CHECK(cudaEventSynchronize(events.after_d2h.get()));
  return {ElapsedMs(events.start.get(), events.after_h2d.get()),
          ElapsedMs(events.after_kernel.get(), events.after_d2h.get()),
          ElapsedMs(events.start.get(), events.after_d2h.get())};
}

template <typename Launch>
double MeasureKernelBatch(const Launch &launch, const CycleEvents &events,
                          std::size_t batch) {
  CUDA_CHECK(cudaEventRecord(events.start.get()));
  for (std::size_t i = 0; i < batch; ++i) {
    launch();
  }
  CUDA_CHECK(cudaEventRecord(events.after_kernel.get()));
  CUDA_CHECK(cudaEventSynchronize(events.after_kernel.get()));
  return ElapsedMs(events.start.get(), events.after_kernel.get());
}

template <typename Launch>
std::size_t CalibrateBatch(const Launch &launch, const CycleEvents &events) {
  for (std::size_t batch = 1; batch < kMaxBatch; batch *= 2) {
    const double elapsed = MeasureKernelBatch(launch, events, batch);
    if (elapsed >= kTargetBatchMs) {
      return batch;
    }
  }
  return kMaxBatch;
}

template <typename Launch>
Timing Measure(const Buffers &buffers, const Launch &launch) {
  const CycleEvents events{CreateEvent(), CreateEvent(), CreateEvent(),
                           CreateEvent()};
  std::array<double, kRepeats> h2d{}, d2h{}, total{}, kernel{};

  for (std::size_t pass = 0; pass < kWarmups; ++pass) {
    MeasureCycle(buffers, launch, events);
  }
  for (std::size_t pass = 0; pass < kRepeats; ++pass) {
    const auto sample = MeasureCycle(buffers, launch, events);
    h2d[pass] = sample.h2d;
    d2h[pass] = sample.d2h;
    total[pass] = sample.total;
  }

  const auto batch = CalibrateBatch(launch, events);
  for (auto &sample : kernel) {
    sample = MeasureKernelBatch(launch, events, batch) / batch;
  }
  return {Summarize(h2d).median, Summarize(d2h).median, Summarize(kernel),
          Summarize(total), batch};
}

void DownloadAndWait(const Buffers &buffers, const Event &complete) {
  Download(buffers);
  CUDA_CHECK(cudaEventRecord(complete.get()));
  CUDA_CHECK(cudaEventSynchronize(complete.get()));
}

bool CheckResult(MatmulMode mode, const Buffers &buffers,
                 const std::vector<float> &expected) {
  std::size_t mismatches = 0;
  for (std::size_t i = 0; i < buffers.c_count; ++i) {
    mismatches += buffers.c.get()[i] != expected[i];
  }
  std::cout << MatmulModeName(mode) << " vs cuBLAS: " << mismatches
            << " mismatches out of " << buffers.c_count
            << " (exact FP32 comparison) | "
            << (mismatches == 0 ? "PASS" : "FAIL") << '\n';
  return mismatches == 0;
}

bool Check(const MatrixShape &shape, const Buffers &buffers,
           const Options &options, const cudaDeviceProp &device,
           cublasHandle_t handle) {
  const auto complete = CreateEvent();
  Upload(buffers);
  CUBLAS_CHECK(RunCublas(handle, buffers.d_a.get(), buffers.d_b.get(),
                         buffers.d_c.get(), shape));
  DownloadAndWait(buffers, complete);
  const std::vector<float> expected(buffers.c.get(),
                                    buffers.c.get() + buffers.c_count);

  bool passed = true;
  for (const auto mode : options.modes) {
    if (mode == MatmulMode::kLibrary) {
      continue;
    }
    const auto config =
        MakeMatmulConfig(mode, shape, kDefaultBlockSide, device);
    CUDA_CHECK(cudaMemsetAsync(buffers.d_c.get(), 0xff,
                               buffers.c_count * sizeof(float)));
    CUDA_CHECK(RunMatmul(mode, buffers.d_a.get(), buffers.d_b.get(),
                         buffers.d_c.get(), shape, config));
    DownloadAndWait(buffers, complete);
    passed &= CheckResult(mode, buffers, expected);
  }
  return passed;
}

void PrintTiming(const MatrixShape &shape, std::string_view mode,
                 std::string_view block, const Timing &timing) {
  std::cout << std::left << std::setw(14) << mode << std::right << std::setw(8)
            << block << std::setw(12) << timing.h2d << std::setw(12)
            << timing.kernel.median << std::setw(12) << timing.d2h
            << std::setw(12) << timing.total.median;
  if (timing.kernel.median > 0) {
    const double gflops =
        2.0 * shape.m * shape.k * shape.n / (timing.kernel.median * 1e6);
    std::cout << std::setw(12) << gflops;
  } else {
    std::cout << std::setw(12) << "n/a";
  }
  std::cout << std::setw(8) << timing.batch << std::setw(15)
            << timing.kernel.iqr_percent << std::setw(14)
            << timing.total.iqr_percent << '\n';
}

template <typename Launch>
void TimeBlocks(MatmulMode mode, const MatrixShape &shape,
                const Buffers &buffers, const cudaDeviceProp &device,
                const Launch &launch) {
  for (const auto block_side : kBlockSides) {
    const auto config = MakeMatmulConfig(mode, shape, block_side, device);
    const auto timing = Measure(buffers, [&] { CUDA_CHECK(launch(config)); });
    const auto side = std::to_string(block_side);
    PrintTiming(shape, MatmulModeName(mode), side + 'x' + side, timing);
  }
}

void TimeTexture(const MatrixShape &shape, const Buffers &buffers,
                 const cudaDeviceProp &device) {
  TextureInputs inputs;
  CUDA_CHECK(inputs.Initialize(buffers.d_a.get(), buffers.d_b.get(), shape));
  try {
    TimeBlocks(MatmulMode::kTexture, shape, buffers, device,
               [&](const LaunchConfig &config) {
                 return RunTexture(inputs, buffers.d_c.get(), config);
               });
  } catch (...) {
    cudaDeviceSynchronize();
    throw;
  }
}

void TimeShape(const MatrixShape &shape, const Buffers &buffers,
               const Options &options, const cudaDeviceProp &device,
               cublasHandle_t handle) {
  std::cout << std::left << std::setw(14) << "Mode" << std::right
            << std::setw(8) << "Block" << std::setw(12) << "H2D ms"
            << std::setw(12) << "Compute ms" << std::setw(12) << "D2H ms"
            << std::setw(12) << "Total ms" << std::setw(12) << "GFLOP/s"
            << std::setw(8) << "Batch" << std::setw(15) << "Compute IQR %"
            << std::setw(14) << "Total IQR %" << '\n';
  for (const auto mode : options.modes) {
    if (mode == MatmulMode::kLibrary) {
      const auto timing = Measure(buffers, [&] {
        CUBLAS_CHECK(RunCublas(handle, buffers.d_a.get(), buffers.d_b.get(),
                               buffers.d_c.get(), shape));
      });
      PrintTiming(shape, MatmulModeName(mode), "-", timing);
    } else if (mode == MatmulMode::kTexture) {
      TimeTexture(shape, buffers, device);
    } else {
      TimeBlocks(mode, shape, buffers, device, [&](const LaunchConfig &config) {
        return RunMatmul(mode, buffers.d_a.get(), buffers.d_b.get(),
                         buffers.d_c.get(), shape, config);
      });
    }
  }
}

int RunBenchmark(const Options &options) {
  int device_id = 0;
  cudaDeviceProp device{};
  CUDA_CHECK(cudaGetDevice(&device_id));
  CUDA_CHECK(cudaGetDeviceProperties(&device, device_id));
  const auto handle =
      (options.check || std::find(options.modes.begin(), options.modes.end(),
                                  MatmulMode::kLibrary) != options.modes.end())
          ? CreateBlas()
          : BlasHandle(nullptr, cublasDestroy);
  std::cout << "Lab 2 | " << device.name << " | seed " << kSeed << '\n';
  if (!options.check) {
    std::cout << kWarmups << " warm-ups | median of " << kRepeats
              << " samples per configuration\n"
                 "Compute: time per launch in a batch with inputs on the GPU.\n"
                 "Total: one H2D + compute + D2H cycle.\n"
                 "All times use CUDA events. Allocation and input generation "
                 "are excluded.\n"
                 "IQR % is 100 * (Q3 - Q1) / median.\n"
              << std::fixed << std::setprecision(4);
  }

  bool passed = true;
  for (const auto &shape : options.shapes) {
    const auto buffers = AllocateBuffers(shape);
    FillInputs(shape, buffers, options.check);
    std::cout << '\n' << shape.m << 'x' << shape.k << 'x' << shape.n << '\n';
    if (options.check) {
      passed &= Check(shape, buffers, options, device, handle.get());
    } else {
      TimeShape(shape, buffers, options, device, handle.get());
    }
  }
  return passed ? 0 : 1;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout
        << "Usage: benchmark [--check] [--mode "
           "naive|tiled|tiled-padded|register|texture|cublas] "
           "[S|MxKxN ...]\n"
           "       benchmark --banks\n"
           "S denotes a square multiplication.\n"
           "Default timings: all modes at 512, 127x65x257 and 2048.\n"
           "--check compares the selected CUDA modes with cuBLAS on exactly "
           "representable inputs.\n";
    return 0;
  }
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--banks") {
      return RunBankBenchmark();
    }
    return RunBenchmark(ParseOptions(argc, argv));
  } catch (const std::invalid_argument &error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

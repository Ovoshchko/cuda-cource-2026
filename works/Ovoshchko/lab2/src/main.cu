#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cuda_buffer.h"
#include "cuda_check.h"
#include "kernels.h"
#include "matrix_shape.h"

namespace {

struct Options {
  std::string_view input;
  std::string_view output;
  MatmulMode mode = MatmulMode::kTiling;
};

struct InputMatrices {
  MatrixShape shape;
  std::vector<float> a;
  std::vector<float> b;
};

Options ParseOptions(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (flag != "--input" && flag != "--output" && flag != "--mode") {
      throw std::invalid_argument("Unknown argument: " + std::string(flag));
    }
    const std::string_view value = ++i < argc ? argv[i] : "";
    if (value.empty() || value.substr(0, 2) == "--") {
      throw std::invalid_argument("Missing value for " + std::string(flag));
    }
    if (flag == "--input") {
      options.input = value;
    } else if (flag == "--output") {
      options.output = value;
    } else {
      options.mode = ParseMatmulMode(value);
      if (options.mode == MatmulMode::kLibrary) {
        throw std::invalid_argument(
            "The cublas mode is available in benchmark");
      }
    }
  }
  if (options.input.empty() || options.output.empty()) {
    throw std::invalid_argument(
        "--input and --output are required. See --help.");
  }
  return options;
}

void PrintHelp() {
  std::cout
      << "Usage: submission --input PATH --output PATH "
         "[--mode naive|tiled|tiled-padded|register|texture]\n"
         "Default mode: tiled.\n"
         "Input: positive M K N, then FP32 matrices A (M x K) and B (K x N) by "
         "row.\n"
         "Output format: M N, then C (M x N) by row.\n";
}

std::size_t ReadDimension(std::istream &file, const char *name) {
  std::string token;
  if (file >> token) {
    std::string_view text = token;
    if (text.front() == '+') {
      text.remove_prefix(1);
    }
    const auto value = ParsePositiveDimension(text);
    if (value > 0) {
      return value;
    }
  }
  throw std::invalid_argument(std::string("Expected a positive dimension ") +
                              name);
}

std::vector<float> ReadMatrix(std::istream &file, std::size_t count,
                              char matrix) {
  std::vector<float> values;
  std::string token;
  for (std::size_t i = 0; i < count; ++i) {
    if (file >> token) {
      char *end = nullptr;
      const float value = std::strtof(token.c_str(), &end);
      if (end == token.c_str() + token.size() && std::isfinite(value)) {
        values.push_back(value);
        continue;
      }
    }
    throw std::invalid_argument(
        std::string("Expected a finite float in matrix ") + matrix +
        " at element " + std::to_string(i + 1));
  }
  return values;
}

InputMatrices ReadInput(std::string_view path) {
  std::ifstream file{std::string(path)};
  if (!file) {
    throw std::invalid_argument("Cannot open input file: " + std::string(path));
  }
  const MatrixShape shape{ReadDimension(file, "M"), ReadDimension(file, "K"),
                          ReadDimension(file, "N")};
  const auto a_count = MatrixElementCount(shape.m, shape.k);
  const auto b_count = MatrixElementCount(shape.k, shape.n);
  MatrixElementCount(shape.m, shape.n);

  InputMatrices input{shape, ReadMatrix(file, a_count, 'A'),
                      ReadMatrix(file, b_count, 'B')};
  file >> std::ws;
  if (file.bad() || !file.eof()) {
    throw std::invalid_argument(
        "Expected the end of the input file after matrix B");
  }
  return input;
}

void WriteOutput(std::string_view path, const MatrixShape &shape,
                 const float *result) {
  const auto count = MatrixElementCount(shape.m, shape.n);
  if (!std::all_of(result, result + count,
                   [](float value) { return std::isfinite(value); })) {
    throw std::runtime_error(
        "Matrix multiplication produced a non-finite value");
  }
  std::ofstream file{std::string(path)};
  if (!file) {
    throw std::runtime_error("Cannot open output file: " + std::string(path));
  }
  file.imbue(std::locale::classic());
  file << shape.m << ' ' << shape.n << '\n'
       << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (std::size_t i = 0; i < count; ++i) {
    file << result[i] << (i % shape.n == shape.n - 1 ? '\n' : ' ');
  }
  file.close();
  if (!file) {
    throw std::runtime_error("Cannot write output file: " + std::string(path));
  }
}

void RunSubmission(const Options &options, const InputMatrices &input) {
  const MatrixShape &shape = input.shape;
  const auto c_count = MatrixElementCount(shape.m, shape.n);
  int device_id = 0;
  cudaDeviceProp device{};
  CUDA_CHECK(cudaGetDevice(&device_id));
  CUDA_CHECK(cudaGetDeviceProperties(&device, device_id));
  const auto config =
      MakeMatmulConfig(options.mode, shape, kDefaultBlockSide, device);
  const auto a_bytes = input.a.size() * sizeof(float);
  const auto b_bytes = input.b.size() * sizeof(float);
  const auto c_bytes = c_count * sizeof(float);

  const auto c_host = AllocateHost(c_bytes);
  const auto a_device = AllocateDevice(a_bytes);
  const auto b_device = AllocateDevice(b_bytes);
  const auto c_device = AllocateDevice(c_bytes);

  CUDA_CHECK(cudaMemcpy(a_device.get(), input.a.data(), a_bytes,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(b_device.get(), input.b.data(), b_bytes,
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(RunMatmul(options.mode, a_device.get(), b_device.get(),
                       c_device.get(), shape, config));
  CUDA_CHECK(cudaMemcpy(c_host.get(), c_device.get(), c_bytes,
                        cudaMemcpyDeviceToHost));
  WriteOutput(options.output, shape, c_host.get());
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }
  try {
    const Options options = ParseOptions(argc, argv);
    const InputMatrices input = ReadInput(options.input);
    RunSubmission(options, input);
    return 0;
  } catch (const std::invalid_argument &error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "cuda_buffer.h"
#include "kernels.h"

namespace {

class InputError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct Options {
  std::string input;
  std::string output;
  Mode mode = Mode::tiled;
  int tile = 16;
};

int ReadPositiveInt(std::string_view token, const char* name) {
  if (!token.empty() && token.front() == '+') {
    token.remove_prefix(1);
  }
  int value = 0;
  const auto end = token.data() + token.size();
  const auto parsed = std::from_chars(token.data(), end, value);
  if (parsed.ec != std::errc{} || parsed.ptr != end || value <= 0) {
    throw InputError(std::string(name) + " must be a positive integer");
  }
  return value;
}

void SetOption(Options& options, std::string_view flag,
               std::string_view value) {
  if (flag == "--input") {
    options.input = value;
  } else if (flag == "--output") {
    options.output = value;
  } else if (flag == "--mode" && value == "naive") {
    options.mode = Mode::naive;
  } else if (flag == "--mode" && value == "tiled") {
    options.mode = Mode::tiled;
  } else if (flag == "--tile") {
    options.tile = ReadPositiveInt(value, "tile");
    if (!SupportedTile(options.tile)) {
      throw InputError("tile must be 8, 16 or 32");
    }
  } else {
    throw InputError("Invalid option or value: " + std::string(flag));
  }
}

Options ParseOptions(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; i += 2) {
    const std::string_view flag = argv[i];
    const std::string_view value = i + 1 < argc ? argv[i + 1] : "";
    if (value.empty() || value.substr(0, 2) == "--") {
      throw InputError("Missing value for " + std::string(flag));
    }
    SetOption(options, flag, value);
  }
  if (options.input.empty() || options.output.empty()) {
    throw InputError("--input and --output are required");
  }
  return options;
}

std::size_t MatrixSize(int rows, int cols) {
  const auto count = static_cast<std::size_t>(rows);
  if (count > std::vector<float>().max_size() / cols) {
    throw InputError("Matrix dimensions are too large");
  }
  return count * cols;
}

std::vector<float> ReadMatrix(std::istream& file, std::size_t count,
                              const char* name) {
  std::vector<float> matrix;
  std::string token;
  for (std::size_t i = 0; i < count; ++i) {
    if (!(file >> token)) {
      throw InputError(std::string("Not enough values for matrix ") + name);
    }
    char* end = nullptr;
    const float value = std::strtof(token.c_str(), &end);
    if (end != token.c_str() + token.size() || !std::isfinite(value)) {
      throw InputError(std::string("Expected a finite FP32 value in ") + name);
    }
    matrix.push_back(value);
  }
  return matrix;
}

struct Input {
  Shape shape;
  std::vector<float> a;
  std::vector<float> b;
};

Input ReadInput(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    throw InputError("Cannot open input: " + path);
  }
  std::string m, k, n;
  if (!(file >> m >> k >> n)) {
    throw InputError("Expected M K N");
  }
  const Shape shape{ReadPositiveInt(m, "M"), ReadPositiveInt(k, "K"),
                    ReadPositiveInt(n, "N")};
  MatrixSize(shape.m, shape.n);
  Input input{shape, ReadMatrix(file, MatrixSize(shape.m, shape.k), "A"),
              ReadMatrix(file, MatrixSize(shape.k, shape.n), "B")};
  std::string extra;
  if (file >> extra || file.bad()) {
    throw InputError("Unexpected trailing data or input read failure");
  }
  return input;
}

std::vector<float> Multiply(const Input& input, Mode mode, int tile) {
  const DeviceBuffer a(input.a.size());
  const DeviceBuffer b(input.b.size());
  std::vector<float> result(MatrixSize(input.shape.m, input.shape.n));
  const DeviceBuffer c(result.size());
  a.Upload(input.a.data());
  b.Upload(input.b.data());
  LaunchMatmul(a.Data(), b.Data(), c.Data(), input.shape, mode, tile);
  c.Download(result.data());
  return result;
}

void WriteResult(const std::string& path, Shape shape,
                 const std::vector<float>& matrix) {
  if (!std::all_of(matrix.begin(), matrix.end(),
                   [](float value) { return std::isfinite(value); })) {
    throw std::runtime_error("Matrix product is not finite in FP32");
  }
  std::ofstream file(path);
  file << shape.m << ' ' << shape.n << '\n'
       << std::setprecision(std::numeric_limits<float>::max_digits10);
  for (int row = 0; row < shape.m && file; ++row) {
    const auto base = static_cast<std::size_t>(row) * shape.n;
    for (int col = 0; col < shape.n; ++col) {
      file << matrix[base + col] << (col + 1 == shape.n ? '\n' : ' ');
    }
  }
  file.close();
  if (!file) {
    throw std::runtime_error("Cannot write output: " + path);
  }
}

void PrintHelp() {
  std::cout << "Usage: submission --input PATH --output PATH [--mode MODE] "
               "[--tile T]\n"
               "  MODE: naive or tiled (default)\n"
               "  T: block width and height, 8, 16 (default) or 32\n"
               "  Input: M K N, followed by row-major FP32 matrices A and B\n"
               "  Output: M N, followed by row-major FP32 matrix C\n"
               "  M, K and N must be positive.\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    PrintHelp();
    return 0;
  }
  try {
    const Options options = ParseOptions(argc, argv);
    const Input input = ReadInput(options.input);
    WriteResult(options.output, input.shape,
                Multiply(input, options.mode, options.tile));
  } catch (const InputError& error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

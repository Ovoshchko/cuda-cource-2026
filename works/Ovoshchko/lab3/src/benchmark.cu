#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "cuda_check.h"
#include "image.h"
#include "sobel.h"
#include "sobel_mode.h"

namespace {

constexpr int warmups = 5;
constexpr int sample_count = 11;
constexpr int batch_size = 20;
constexpr int default_interior_tolerance = 5;
constexpr std::uint8_t unwritten_pixel = 123;
constexpr unsigned int seed = 42;
constexpr int sobel_x[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
constexpr int sobel_y[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

using Pixels = std::vector<std::uint8_t>;
using Event = std::unique_ptr<CUevent_st, decltype(&cudaEventDestroy)>;

struct Options {
  bool check = false;
  std::vector<SobelMode> modes;
  std::vector<ImageShape> shapes;
  std::vector<std::string> input_paths;
  std::vector<dim3> blocks;

  bool Includes(SobelMode mode) const {
    return modes.empty() ||
           std::find(modes.begin(), modes.end(), mode) != modes.end();
  }
};

int ParseDimension(std::string_view text) {
  int value = 0;
  if (!text.empty()) {
    const auto *end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec == std::errc{} && result.ptr == end && value > 0) {
      return value;
    }
  }
  throw std::invalid_argument("Invalid dimension: " + std::string(text));
}

ImageShape ParseShape(std::string_view text) {
  const auto separator = text.find('x');
  if (separator == std::string_view::npos) {
    throw std::invalid_argument("Expected WxH, got " + std::string(text));
  }
  return {ParseDimension(text.substr(0, separator)),
          ParseDimension(text.substr(separator + 1))};
}

dim3 ParseBlock(std::string_view text) {
  const auto shape = ParseShape(text);
  if (shape.width > 1024 / shape.height) {
    throw std::invalid_argument("A block can contain at most 1024 threads");
  }
  return dim3(shape.width, shape.height);
}

std::string_view ReadOptionValue(int argc, char **argv, int &index) {
  if (index + 1 == argc ||
      std::string_view(argv[index + 1]).substr(0, 2) == "--") {
    throw std::invalid_argument("Missing value for " +
                                std::string(argv[index]));
  }
  return argv[++index];
}

Options ParseOptions(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--check") {
      options.check = true;
    } else if (arg == "--mode") {
      options.modes.push_back(ParseSobelMode(ReadOptionValue(argc, argv, i)));
    } else if (arg == "--block") {
      options.blocks.push_back(ParseBlock(ReadOptionValue(argc, argv, i)));
    } else if (arg == "--input") {
      options.input_paths.emplace_back(ReadOptionValue(argc, argv, i));
    } else if (arg.substr(0, 2) == "--") {
      throw std::invalid_argument("Unknown option: " + std::string(arg));
    } else {
      options.shapes.push_back(ParseShape(arg));
    }
  }
  if (options.check && options.shapes.empty() && options.input_paths.empty()) {
    options.shapes = {{641, 479}, {1920, 1080}, {3840, 2160}};
  }
  if (options.blocks.empty()) {
    options.blocks = {dim3(8, 8), dim3(16, 16), dim3(32, 8)};
  }
  return options;
}

std::vector<std::string> FindDataPngs() {
  std::vector<std::string> paths;
  for (const auto &entry : std::filesystem::directory_iterator("data")) {
    if (entry.is_regular_file() && entry.path().extension() == ".png") {
      paths.push_back(entry.path().string());
    }
  }
  if (paths.empty()) {
    throw std::invalid_argument("No PNG files in data/. Use --input PATH.png");
  }
  std::sort(paths.begin(), paths.end());
  return paths;
}

Pixels MakeInput(ImageShape shape) {
  std::mt19937 random(seed);
  Pixels input(shape.PixelCount());
  for (auto &pixel : input) {
    pixel = static_cast<std::uint8_t>(random() & 0xff);
  }
  return input;
}

Pixels ReferenceSobel(ImageShape shape, const Pixels &input) {
  const auto stride = static_cast<std::size_t>(shape.width);
  Pixels expected(shape.PixelCount(), 0);
  for (int y = 1; y < shape.height - 1; ++y) {
    for (int x = 1; x < shape.width - 1; ++x) {
      const auto i = y * stride + x;
      int gx = 0;
      int gy = 0;
      for (int dy = 0; dy < 3; ++dy) {
        const auto row = static_cast<std::size_t>(y + dy - 1) * stride;
        for (int dx = 0; dx < 3; ++dx) {
          const int pixel = input[row + x + dx - 1];
          gx += sobel_x[dy][dx] * pixel;
          gy += sobel_y[dy][dx] * pixel;
        }
      }
      const int magnitude = std::lround(std::sqrt(gx * gx + gy * gy));
      expected[i] = static_cast<std::uint8_t>(std::min(magnitude, 255));
    }
  }
  return expected;
}

bool ComparePixels(ImageShape shape, const Pixels &expected,
                   const Pixels &actual, int interior_tolerance) {
  int max_error = 0;
  std::size_t different = 0;
  std::size_t outside_tolerance = 0;
  for (int y = 0; y < shape.height; ++y) {
    for (int x = 0; x < shape.width; ++x) {
      const auto i = static_cast<std::size_t>(y) * shape.width + x;
      const int error = std::abs(actual[i] - expected[i]);
      const bool border =
          x == 0 || y == 0 || x == shape.width - 1 || y == shape.height - 1;
      max_error = std::max(max_error, error);
      different += error != 0;
      outside_tolerance += error > (border ? 0 : interior_tolerance);
    }
  }
  std::cout << "max error " << max_error << " | " << different
            << " different | " << outside_tolerance << '/' << actual.size()
            << " outside tolerance | "
            << (outside_tolerance == 0 ? "PASS" : "FAIL") << '\n';
  return outside_tolerance == 0;
}

bool Check(const DeviceImage &device, SobelMode mode, dim3 block,
           ImageShape shape, const Pixels &expected, Pixels &actual,
           int interior_tolerance) {
  device.ClearOutput(unwritten_pixel);
  device.Launch(mode, block);
  device.Download(actual.data());
  return ComparePixels(shape, expected, actual, interior_tolerance);
}

Pixels ReferenceGrayscale(const Image &image) {
  if (image.channels == 1) {
    return image.pixels;
  }
  Pixels grayscale(image.shape.PixelCount());
  for (std::size_t i = 0; i < grayscale.size(); ++i) {
    const auto *rgb = image.pixels.data() + 3 * i;
    grayscale[i] = (299 * rgb[0] + 587 * rgb[1] + 114 * rgb[2] + 500) / 1000;
  }
  return grayscale;
}

bool CheckPngOutput(const char *input_path, const char *output_path) {
  const Image input = ReadPng(input_path);
  const Image output = ReadPng(output_path);
  if (output.channels != 1 || output.shape.width != input.shape.width ||
      output.shape.height != input.shape.height) {
    throw std::invalid_argument(
        "Expected an 8-bit grayscale output matching the input dimensions");
  }
  std::cout << "PNG " << input.shape.width << 'x' << input.shape.height
            << " | tolerance 0 on the border, " << default_interior_tolerance
            << " in the interior\n";
  return ComparePixels(input.shape,
                       ReferenceSobel(input.shape, ReferenceGrayscale(input)),
                       output.pixels, default_interior_tolerance);
}

Event CreateEvent() {
  cudaEvent_t event = nullptr;
  CUDA_CHECK(cudaEventCreate(&event));
  return Event(event, cudaEventDestroy);
}

float Measure(const DeviceImage &device, SobelMode mode, dim3 block) {
  const auto start = CreateEvent();
  const auto stop = CreateEvent();
  for (int i = 0; i < warmups; ++i) {
    device.Launch(mode, block);
  }

  std::array<float, sample_count> samples{};
  for (auto &sample : samples) {
    CUDA_CHECK(cudaEventRecord(start.get()));
    for (int i = 0; i < batch_size; ++i) {
      device.Launch(mode, block);
    }
    CUDA_CHECK(cudaEventRecord(stop.get()));
    CUDA_CHECK(cudaEventSynchronize(stop.get()));
    CUDA_CHECK(cudaEventElapsedTime(&sample, start.get(), stop.get()));
    sample /= batch_size;
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

bool RunCase(ImageShape shape, const Pixels &input, const Options &options,
             std::string_view label, Pixels expected = {}) {
  const int interior_tolerance =
      expected.empty() ? default_interior_tolerance : 0;
  if (options.check && expected.empty()) {
    expected = ReferenceSobel(shape, input);
  }
  Pixels actual(expected.size());
  DeviceImage device(shape);
  device.Upload(input.data(), 1);

  bool passed = true;
  std::cout << label << ' ' << shape.width << 'x' << shape.height;
  if (options.check) {
    std::cout << " | tolerance 0 on the border, " << interior_tolerance
              << " in the interior";
  }
  std::cout << '\n';
  for (const auto &[mode, name] : sobel_variants) {
    if (!options.Includes(mode)) {
      continue;
    }
    for (const auto block : options.blocks) {
      std::cout << "  " << name << " | " << block.x << 'x' << block.y << " | ";
      if (options.check) {
        passed &= Check(device, mode, block, shape, expected, actual,
                        interior_tolerance);
      } else {
        const float ms = Measure(device, mode, block);
        std::cout << ms << " ms\n";
      }
    }
  }
  return passed;
}

bool RunBenchmark(const Options &options) {
  int device_id = 0;
  cudaDeviceProp device{};
  CUDA_CHECK(cudaGetDevice(&device_id));
  CUDA_CHECK(cudaGetDeviceProperties(&device, device_id));
  std::cout << device.name << " | seed " << seed << '\n';

  bool passed = true;
  if (options.check) {
    passed &= RunCase({17, 19}, Pixels(17 * 19, 127), options, "Constant",
                      Pixels(17 * 19, 0));
    passed &= RunCase({3, 3}, {20, 23, 26, 24, 27, 30, 28, 31, 34}, options,
                      "Gradient (center 40)", {0, 0, 0, 0, 40, 0, 0, 0, 0});
    passed &= RunCase({3, 3}, {2, 0, 0, 0, 0, 0, 0, 0, 0}, options,
                      "Rounding (center 3)", {0, 0, 0, 0, 3, 0, 0, 0, 0});
    passed &= RunCase({3, 3}, {0, 0, 255, 0, 0, 255, 0, 0, 255}, options,
                      "Sharp edge (center 255)", {0, 0, 0, 0, 255, 0, 0, 0, 0});
    passed &= RunCase({1, 1}, {127}, options, "Single pixel", {0});
    passed &=
        RunCase({2, 5}, MakeInput({2, 5}), options, "Tiny", Pixels(10, 0));
    passed &=
        RunCase({5, 1}, MakeInput({5, 1}), options, "Single row", Pixels(5, 0));
  } else {
    std::cout << warmups << " warm-ups | median of " << sample_count
              << " CUDA-event samples | " << batch_size
              << " launches per sample\n"
              << std::fixed << std::setprecision(5);
  }
  for (const auto shape : options.shapes) {
    passed &= RunCase(shape, MakeInput(shape), options, "Random");
  }
  const auto input_paths =
      !options.check && options.shapes.empty() && options.input_paths.empty()
          ? FindDataPngs()
          : options.input_paths;
  for (const auto &path : input_paths) {
    const Image image = ReadPng(path);
    const auto filename = std::filesystem::path(path).filename().string();
    passed &= RunCase(image.shape, ReferenceGrayscale(image), options,
                      "PNG " + filename);
  }
  return passed;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << "Usage: benchmark [--check] [--mode MODE ...] "
                 "[--block WxH ...] [--input PATH.png ...] [WxH ...]\n"
                 "       benchmark --check-output INPUT.png OUTPUT.png\n"
                 "Modes: global, shared, packed-shuffle.\n"
                 "Repeat --mode to compare selected modes.\n"
                 "Default timings: PNG files in data/.\n"
                 "Repeat --input to select PNG files. WxH generates an image.\n"
                 "Default blocks: 8x8, 16x16, 32x8.\n"
                 "Supported shared blocks: 8x8, 16x16, 32x8.\n"
                 "--check compares GPU output with the CPU reference.\n";
    return 0;
  }
  try {
    if (argc > 1 && std::string_view(argv[1]) == "--check-output") {
      if (argc != 4) {
        throw std::invalid_argument(
            "--check-output needs an input and output PNG");
      }
      return CheckPngOutput(argv[2], argv[3]) ? 0 : 1;
    }
    return RunBenchmark(ParseOptions(argc, argv)) ? 0 : 1;
  } catch (const std::invalid_argument &error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "image.h"
#include "sobel.h"
#include "sobel_mode.h"

namespace {

struct Options {
  std::string input;
  std::string output;
  SobelMode mode = SobelMode::kGlobal;
};

Options ParseOptions(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (i + 1 == argc || std::string_view(argv[i + 1]).substr(0, 2) == "--") {
      throw std::invalid_argument("Missing value for " + std::string(flag));
    }
    const char *value = argv[++i];
    if (flag == "--input") {
      options.input = value;
    } else if (flag == "--output") {
      options.output = value;
    } else if (flag == "--mode") {
      options.mode = ParseSobelMode(value);
    } else {
      throw std::invalid_argument("Unknown option: " + std::string(flag));
    }
  }
  if (options.input.empty() || options.output.empty()) {
    throw std::invalid_argument("--input and --output are required");
  }
  return options;
}

void FilterPng(const Options &options) {
  const auto image = ReadPng(options.input);
  const auto shape = image.shape;
  DeviceImage device(shape);
  device.Upload(image.pixels.data(), image.channels);
  device.Launch(options.mode, dim3(16, 16));
  Image edges{shape, 1, std::vector<std::uint8_t>(shape.PixelCount())};
  device.Download(edges.pixels.data());
  WritePng(options.output, edges);
}

}  // namespace

int main(int argc, char **argv) {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << "Usage: submission --input input.png --output edges.png "
                 "[--mode global|shared|packed-shuffle]\n"
                 "Input: 8-bit RGB or grayscale PNG without transparency.\n"
                 "Output: 8-bit grayscale PNG. Default mode: global.\n";
    return 0;
  }
  try {
    FilterPng(ParseOptions(argc, argv));
    return 0;
  } catch (const std::invalid_argument &error) {
    std::cerr << error.what() << '\n';
    return 2;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

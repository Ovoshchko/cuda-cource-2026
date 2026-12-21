#include <cstdio>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "sobel.h"
#include "stb_image_write.h"

namespace {

// Параметры командной строки.
struct Options {
  std::string input_path;
  std::string output_path;
  std::string mode = "global";
};

enum class ParseResult { kOk, kHelp, kError };

void PrintHelp() {
  std::printf(
      "Lab 3: Sobel operator on GPU\n"
      "\n"
      "Usage:\n"
      "  submission --help\n"
      "  submission --input <file> --output <file> [--mode <mode>]\n"
      "\n"
      "Arguments:\n"
      "  --input <file>   input: 8-bit PNG, RGB or gray, no alpha\n"
      "  --output <file>  output: 8-bit gray PNG of the same size\n"
      "  --mode <mode>    global or shared (default: global)\n"
      "\n"
      "Exit codes: 0 - success, 1 - runtime or write error,\n"
      "2 - bad arguments or bad input.\n");
}

// Разбор аргументов командной строки.
ParseResult ParseArgs(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--help") {
      return ParseResult::kHelp;
    } else if (arg == "--input" && i + 1 < argc) {
      options->input_path = argv[++i];
    } else if (arg == "--output" && i + 1 < argc) {
      options->output_path = argv[++i];
    } else if (arg == "--mode" && i + 1 < argc) {
      options->mode = argv[++i];
    } else {
      std::fprintf(stderr, "Unknown or incomplete argument: %s\n", arg.c_str());
      return ParseResult::kError;
    }
  }
  if (options->input_path.empty() || options->output_path.empty()) {
    std::fprintf(stderr,
                 "Both --input and --output are required (see --help)\n");
    return ParseResult::kError;
  }
  if (options->mode != "global" && options->mode != "shared") {
    std::fprintf(stderr, "Unknown mode: %s (use global or shared)\n",
                 options->mode.c_str());
    return ParseResult::kError;
  }
  return ParseResult::kOk;
}

// Переводит картинку в серую по формуле из задания:
// Y = (299 R + 587 G + 114 B + 500) / 1000 (деление целочисленное).
// Серая картинка (1 канал) остаётся как есть.
std::vector<unsigned char> ToGray(const unsigned char* pixels, int width,
                                  int height, int channels) {
  std::vector<unsigned char> gray(width * height);
  for (int i = 0; i < width * height; ++i) {
    if (channels == 1) {
      gray[i] = pixels[i];
    } else {
      int r = pixels[i * 3];
      int g = pixels[i * 3 + 1];
      int b = pixels[i * 3 + 2];
      gray[i] = (299 * r + 587 * g + 114 * b + 500) / 1000;
    }
  }
  return gray;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  ParseResult parsed = ParseArgs(argc, argv, &options);
  if (parsed == ParseResult::kHelp) {
    PrintHelp();
    return 0;
  }
  if (parsed == ParseResult::kError) {
    return 2;
  }

  // Читаем PNG. channels: 1 - серая картинка, 3 - RGB.
  int width = 0;
  int height = 0;
  int channels = 0;
  unsigned char* pixels =
      stbi_load(options.input_path.c_str(), &width, &height, &channels, 0);
  if (pixels == nullptr) {
    std::fprintf(stderr, "Cannot read %s: %s\n", options.input_path.c_str(),
                 stbi_failure_reason());
    return 2;
  }
  if (channels != 1 && channels != 3) {
    std::fprintf(stderr, "Need RGB or gray PNG without alpha\n");
    stbi_image_free(pixels);
    return 2;
  }

  std::vector<unsigned char> gray = ToGray(pixels, width, height, channels);
  stbi_image_free(pixels);

  // Применяем фильтр на GPU в выбранном режиме.
  std::vector<unsigned char> edges;
  SobelVariant variant =
      options.mode == "shared" ? SobelVariant::kShared : SobelVariant::kGlobal;
  SobelOnGpu(gray, width, height, variant, &edges);

  // Пишем одноканальный PNG. Последний аргумент - длина строки в байтах.
  if (stbi_write_png(options.output_path.c_str(), width, height, 1,
                     edges.data(), width) == 0) {
    std::fprintf(stderr, "Cannot write %s\n", options.output_path.c_str());
    return 1;
  }
  std::printf("Saved edge map %dx%d to %s\n", width, height,
              options.output_path.c_str());
  return 0;
}
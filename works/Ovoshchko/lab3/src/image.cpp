#include "image.h"

#include <fstream>
#include <limits>
#include <stdexcept>

#include "../third_party/lodepng/system_header.h"

namespace {

void CheckPngRead(unsigned int error, const std::string &path) {
  if (error != 0) {
    throw std::invalid_argument("Cannot read PNG " + path + ": " +
                                lodepng_error_text(error));
  }
}

std::invalid_argument UnsupportedPng(const std::string &path) {
  return std::invalid_argument(
      "Expected an 8-bit RGB or grayscale PNG without transparency: " + path);
}

}  // namespace

Image ReadPng(const std::string &path) {
  std::vector<std::uint8_t> encoded;
  CheckPngRead(lodepng::load_file(encoded, path), path);

  lodepng::State state;
  unsigned int width = 0;
  unsigned int height = 0;
  CheckPngRead(
      lodepng_inspect(&width, &height, &state, encoded.data(), encoded.size()),
      path);
  const auto color_type = state.info_png.color.colortype;
  if (state.info_png.color.bitdepth != 8 ||
      (color_type != LCT_RGB && color_type != LCT_GREY)) {
    throw UnsupportedPng(path);
  }
  if (width > std::numeric_limits<int>::max() ||
      height > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("PNG dimensions are too large: " + path);
  }

  Image image{{static_cast<int>(width), static_cast<int>(height)},
              color_type == LCT_RGB ? 3 : 1,
              {}};
  if (width > image.pixels.max_size() / image.channels / height) {
    throw std::invalid_argument("PNG pixel buffer is too large: " + path);
  }
  state.decoder.color_convert = 0;
  CheckPngRead(lodepng::decode(image.pixels, width, height, state, encoded),
               path);
  if (state.info_png.color.key_defined) {
    throw UnsupportedPng(path);
  }
  return image;
}

void WritePng(const std::string &path, const Image &image) {
  if (image.channels != 1 || image.shape.width <= 0 ||
      image.shape.height <= 0 ||
      image.shape.PixelCount() != image.pixels.size()) {
    throw std::runtime_error("Expected a grayscale image to write: " + path);
  }

  lodepng::State state;
  state.info_raw.colortype = LCT_GREY;
  state.info_raw.bitdepth = 8;
  state.info_png.color.colortype = LCT_GREY;
  state.info_png.color.bitdepth = 8;
  state.encoder.auto_convert = 0;

  std::vector<std::uint8_t> encoded;
  const auto error = lodepng::encode(encoded, image.pixels, image.shape.width,
                                     image.shape.height, state);
  if (error != 0) {
    throw std::runtime_error("Cannot encode PNG " + path + ": " +
                             lodepng_error_text(error));
  }
  if (encoded.size() > std::numeric_limits<std::streamsize>::max()) {
    throw std::runtime_error("PNG is too large to write: " + path);
  }
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char *>(encoded.data()),
               static_cast<std::streamsize>(encoded.size()));
  output.close();
  if (!output) {
    throw std::runtime_error("Cannot write PNG: " + path);
  }
}

#include "image.h"

#include <lodepng.h>

#include <limits>
#include <string>
#include <vector>

namespace {

int ChannelCount(const LodePNGColorMode& color) {
  if (color.bitdepth != 8) {
    return 0;
  }
  if (color.colortype == LCT_GREY) {
    return 1;
  }
  if (color.colortype == LCT_RGB) {
    return 3;
  }
  return 0;
}

bool Rejected(const std::string& path, std::string& error) {
  error = "нужен 8-битный PNG без прозрачности, RGB или серый: " + path;
  return false;
}

}  // namespace

bool LoadPng(const std::string& path, Image& image, std::string& error) {
  std::vector<unsigned char> file_bytes;
  unsigned status = lodepng::load_file(file_bytes, path);
  if (status != 0) {
    error = "не удалось открыть входной файл: " + path;
    return false;
  }

  unsigned width = 0;
  unsigned height = 0;
  lodepng::State state;
  status = lodepng_inspect(&width, &height, &state, file_bytes.data(),
                           file_bytes.size());
  if (status != 0) {
    error = "не PNG: " + path;
    return false;
  }

  const int channels = ChannelCount(state.info_png.color);
  const auto max_dimension =
      static_cast<unsigned>(std::numeric_limits<int>::max());
  if (channels == 0 || width == 0 || height == 0 || width > max_dimension ||
      height > max_dimension) {
    return Rejected(path, error);
  }

  state.info_raw.colortype = state.info_png.color.colortype;
  state.info_raw.bitdepth = 8;
  status = lodepng::decode(image.pixels, width, height, state, file_bytes);
  if (status != 0 || state.info_png.color.key_defined != 0) {
    return Rejected(path, error);
  }

  image.width = static_cast<int>(width);
  image.height = static_cast<int>(height);
  image.channels = channels;
  return true;
}

bool SaveGrayPng(const std::string& path,
                 const std::vector<std::uint8_t>& pixels, int width, int height,
                 std::string& error) {
  lodepng::State state;
  state.info_raw.colortype = LCT_GREY;
  state.info_raw.bitdepth = 8;
  state.info_png.color.colortype = LCT_GREY;
  state.info_png.color.bitdepth = 8;
  state.encoder.auto_convert = 0;

  std::vector<unsigned char> png_bytes;
  unsigned status =
      lodepng::encode(png_bytes, pixels, static_cast<unsigned>(width),
                      static_cast<unsigned>(height), state);
  if (status == 0) {
    status = lodepng::save_file(png_bytes, path);
  }
  if (status != 0) {
    error = "не удалось открыть файл результата: " + path;
    return false;
  }
  return true;
}

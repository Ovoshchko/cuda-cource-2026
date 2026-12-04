#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "image_shape.h"

struct Image {
  ImageShape shape;
  int channels;
  std::vector<std::uint8_t> pixels;
};

Image ReadPng(const std::string &path);
void WritePng(const std::string &path, const Image &image);

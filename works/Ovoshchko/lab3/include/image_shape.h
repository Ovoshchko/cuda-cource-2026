#pragma once

#include <cstddef>

struct ImageShape {
  int width;
  int height;

  std::size_t PixelCount() const {
    return static_cast<std::size_t>(width) * height;
  }
};

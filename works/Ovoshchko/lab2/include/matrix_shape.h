#pragma once

#include <charconv>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <system_error>

struct MatrixShape {
  std::size_t m;
  std::size_t k;
  std::size_t n;
};

inline std::size_t ParsePositiveDimension(std::string_view text) {
  if (text.empty()) {
    return 0;
  }
  std::size_t value = 0;
  const char *end = text.data() + text.size();
  const auto result = std::from_chars(text.data(), end, value);
  if (result.ec != std::errc{} || result.ptr != end) {
    return 0;
  }
  return value;
}

inline std::size_t MatrixElementCount(std::size_t rows, std::size_t columns) {
  if (rows == 0 || columns == 0) {
    throw std::invalid_argument("Matrix dimensions must be positive");
  }
  if (rows >
      std::numeric_limits<std::size_t>::max() / sizeof(float) / columns) {
    throw std::invalid_argument("Matrix dimensions are too large");
  }
  return rows * columns;
}

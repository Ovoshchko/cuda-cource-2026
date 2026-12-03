#pragma once

#include <cstddef>
#include <cstdint>

#include "sobel.h"

void LaunchGrayscale(const std::uint8_t *rgb, std::uint8_t *gray,
                     std::size_t pixel_count);
void LaunchSobel(const std::uint8_t *input, std::uint8_t *output,
                 ImageShape shape, SobelMode mode, dim3 block);

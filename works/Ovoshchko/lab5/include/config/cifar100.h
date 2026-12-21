#pragma once

#include <array>
#include <cstdint>
#include <limits>

namespace lab5 {

inline constexpr int image_channels_constant = 3;
inline constexpr int image_size_constant = 32;
inline constexpr int image_elements_constant =
    image_channels_constant * image_size_constant * image_size_constant;
inline constexpr int class_count_constant = 100;

inline constexpr int crop_padding_constant = 4;
inline constexpr std::array<float, 3> channel_mean_constant{0.5071f, 0.4867f,
                                                            0.4408f};
inline constexpr std::array<float, 3> channel_std_constant{0.2675f, 0.2565f,
                                                           0.2761f};

inline constexpr int coarse_class_count_constant = 20;
inline constexpr int label_bytes_constant = 2;
inline constexpr int record_bytes_constant =
    label_bytes_constant + image_elements_constant;
inline constexpr float max_pixel_value_constant =
    std::numeric_limits<std::uint8_t>::max();

}  // namespace lab5

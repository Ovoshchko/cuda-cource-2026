#pragma once

#include <array>
#include <cstdint>
#include <limits>

namespace lab5 {

inline constexpr int kImageChannels = 3;
inline constexpr int kImageSize = 32;
inline constexpr int kImageElements = kImageChannels * kImageSize * kImageSize;
inline constexpr int kClassCount = 100;

inline constexpr int kCropPadding = 4;
inline constexpr std::array<float, 3> kChannelMean{0.5071f, 0.4867f, 0.4408f};
inline constexpr std::array<float, 3> kChannelStd{0.2675f, 0.2565f, 0.2761f};

inline constexpr int kCoarseClassCount = 20;
inline constexpr int kLabelBytes = 2;
inline constexpr int kRecordBytes = kLabelBytes + kImageElements;
inline constexpr float kMaxPixelValue =
    std::numeric_limits<std::uint8_t>::max();

}  // namespace lab5

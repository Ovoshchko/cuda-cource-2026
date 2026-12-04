#include <stdexcept>
#include <string>

#include "cuda_check.h"
#include "kernels.h"
#include "sobel.h"

namespace {

std::unique_ptr<std::uint8_t, decltype(&cudaFree)> AllocateDevice(
    std::size_t bytes) {
  void *data = nullptr;
  CUDA_CHECK(cudaMalloc(&data, bytes));
  return {static_cast<std::uint8_t *>(data), cudaFree};
}

}  // namespace

SobelMode ParseSobelMode(std::string_view name) {
  for (const auto &variant : sobel_variants) {
    if (name == variant.name) {
      return variant.mode;
    }
  }
  throw std::invalid_argument("Unknown mode: " + std::string(name));
}

DeviceImage::DeviceImage(ImageShape shape)
    : shape_(shape),
      input_(AllocateDevice(shape.PixelCount())),
      output_(AllocateDevice(shape.PixelCount())) {}

void DeviceImage::UploadRgb(const std::uint8_t *pixels) {
  const auto count = shape_.PixelCount();
  const auto bytes = count * 3;
  const auto rgb = AllocateDevice(bytes);
  CUDA_CHECK(cudaMemcpy(rgb.get(), pixels, bytes, cudaMemcpyHostToDevice));

  LaunchGrayscale(rgb.get(), input_.get(), count);
  CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

void DeviceImage::Upload(const std::uint8_t *pixels, int channels) {
  if (channels == 1) {
    CUDA_CHECK(cudaMemcpy(input_.get(), pixels, shape_.PixelCount(),
                          cudaMemcpyHostToDevice));
  } else if (channels == 3) {
    UploadRgb(pixels);
  } else {
    throw std::invalid_argument("Expected one grayscale or three RGB channels");
  }
}

void DeviceImage::ClearOutput(std::uint8_t value) const {
  CUDA_CHECK(cudaMemset(output_.get(), value, shape_.PixelCount()));
}

void DeviceImage::Launch(SobelMode mode, dim3 block) const {
  LaunchSobel(input_.get(), output_.get(), shape_, mode, block);
}

void DeviceImage::Download(std::uint8_t *output) const {
  CUDA_CHECK(cudaMemcpy(output, output_.get(), shape_.PixelCount(),
                        cudaMemcpyDeviceToHost));
}

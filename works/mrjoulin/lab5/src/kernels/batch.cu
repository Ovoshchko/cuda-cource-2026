/**
 * @file batch.cu
 * @brief Gather, augmentation and normalization of a batch in one Map kernel.
 */

#include "kernels/batch.h"

// Standard library and project headers.
#include <cstddef>

#include "utils/cuda_utils.h"

namespace lab5 {
namespace {

constexpr int map_block = 256;
constexpr int shift_mask = 15;
constexpr int no_augment = AugmentCode(false, 0, 0);

struct Scale {
  float mean[image_channels];
  float inv_std[image_channels];
};

// One thread per output float. Neighbouring threads write neighbouring
// pixels of one row of one channel.
__global__ void GatherKernel(const std::uint8_t* __restrict__ images,
                             const int* __restrict__ labels,
                             const int* __restrict__ order,
                             const int* __restrict__ aug, int rows, Scale scale,
                             float* __restrict__ x,
                             int* __restrict__ batch_labels) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * image_bytes) {
    return;
  }
  const int r = i / image_bytes;
  const int c = (i % image_bytes) / image_pixels;
  const int y = (i % image_pixels) / image_side;
  const int col = i % image_side;
  const int sample = order[r];
  const int code = aug != nullptr ? aug[r] : no_augment;
  // Column of the flipped image, then of the stored one.
  const int flipped_x = col + ((code >> 1) & shift_mask) - max_shift;
  const int src_x = (code & 1) != 0 ? image_side - 1 - flipped_x : flipped_x;
  const int src_y = y + ((code >> 5) & shift_mask) - max_shift;
  float value = 0.0f;
  if (src_x >= 0 && src_x < image_side && src_y >= 0 && src_y < image_side) {
    const std::uint8_t pixel =
        images[static_cast<std::size_t>(sample) * image_bytes +
               c * image_pixels + src_y * image_side + src_x];
    value = (static_cast<float>(pixel) - scale.mean[c]) * scale.inv_std[c];
  }
  x[i] = value;
  if (i % image_bytes == 0) {
    batch_labels[r] = labels[sample];
  }
}

}  // namespace

void GatherBatch(const std::uint8_t* d_images, const int* d_labels,
                 const int* d_order, const int* d_aug, int rows,
                 const Normalization& norm, float* d_x, int* d_batch_labels,
                 cudaStream_t stream) {
  Scale scale{};
  for (int c = 0; c < image_channels; ++c) {
    scale.mean[c] = norm.mean[c];
    scale.inv_std[c] = 1.0f / norm.std[c];
  }
  const int total = rows * image_bytes;
  GatherKernel<<<(total + map_block - 1) / map_block, map_block, 0, stream>>>(
      d_images, d_labels, d_order, d_aug, rows, scale, d_x, d_batch_labels);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace lab5

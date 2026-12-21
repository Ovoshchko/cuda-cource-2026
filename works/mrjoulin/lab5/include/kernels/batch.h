/**
 * @file batch.h
 * @brief Builds a float NCHW batch from images kept on the GPU as bytes:
 * gather by index, optional flip and shift, per-channel normalization.
 */

#ifndef LAB5_KERNELS_BATCH_H
#define LAB5_KERNELS_BATCH_H

#include <cuda_runtime.h>

#include <cstdint>

namespace lab5 {

constexpr int image_side = 32;
constexpr int image_channels = 3;
constexpr int image_pixels = image_side * image_side;
constexpr int image_bytes = image_channels * image_pixels;

/** Largest shift of the random-crop augmentation, pixels. */
constexpr int max_shift = 4;

/** Pixel value p in [0, 255] becomes (p - mean[c]) / std[c]. */
struct Normalization {
  float mean[image_channels] = {0.0f, 0.0f, 0.0f};
  float std[image_channels] = {1.0f, 1.0f, 1.0f};
};

/**
 * Augmentation of one sample: horizontal flip, then a shift by (dx, dy) in
 * [-max_shift, max_shift]; pixels shifted in from outside are 0 after
 * normalization. This is a random 32x32 crop of the image padded by 4.
 */
constexpr int AugmentCode(bool flip, int dx, int dy) {
  return (flip ? 1 : 0) | ((dx + max_shift) << 1) | ((dy + max_shift) << 5);
}

/**
 * For r < rows: sample d_order[r] of the set (d_images: 3072 bytes per
 * sample, R, G, B planes) goes to row r of d_x (rows x 3 x 32 x 32 floats)
 * and its label to d_batch_labels[r]. d_aug holds one AugmentCode per row or
 * is null for no augmentation.
 */
void GatherBatch(const std::uint8_t* d_images, const int* d_labels,
                 const int* d_order, const int* d_aug, int rows,
                 const Normalization& norm, float* d_x, int* d_batch_labels,
                 cudaStream_t stream);

}  // namespace lab5

#endif  // LAB5_KERNELS_BATCH_H

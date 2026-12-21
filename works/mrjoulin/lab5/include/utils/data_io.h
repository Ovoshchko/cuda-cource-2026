/**
 * @file data_io.h
 * @brief CIFAR-100 binary files, predictions, index lists and checkpoints.
 */

#ifndef LAB5_UTILS_DATA_IO_H
#define LAB5_UTILS_DATA_IO_H

#include <cstdint>
#include <string>
#include <vector>

#include "kernels/batch.h"

namespace lab5 {

/** Bytes of one CIFAR-100 record: coarse label, fine label, R, G, B planes. */
constexpr int record_bytes = 2 + image_bytes;
constexpr int coarse_classes = 20;

/** Images (3072 bytes each, as in the file) and fine labels. */
struct Dataset {
  int count = 0;
  std::vector<std::uint8_t> images;
  std::vector<int> labels;
};

/** Trained model: input normalization and the flat parameter array. */
struct Checkpoint {
  Normalization norm;
  std::vector<float> params;
};

/**
 * Reads a CIFAR-100 binary file. Throws InputError when it cannot be read,
 * is empty, is not a whole number of records or has a label out of range.
 */
Dataset ReadCifar(const std::string& path);

/**
 * Throws RuntimeFailure when `output` names the same file as one of
 * `others` (also through a link). Does not open anything for writing.
 */
void CheckOutputPath(const std::string& output,
                     const std::vector<std::string>& others);

/** One integer per line. Throws RuntimeFailure. */
void WriteInts(const std::string& path, const std::vector<int>& values);

/**
 * Binary checkpoint, written to a temporary file and renamed over `path`,
 * so the result is a new regular file even if `path` was a link. Throws
 * RuntimeFailure.
 */
void SaveCheckpoint(const std::string& path, const Checkpoint& checkpoint);

/** Throws InputError when the file is missing, empty or malformed. */
Checkpoint LoadCheckpoint(const std::string& path);

}  // namespace lab5

#endif  // LAB5_UTILS_DATA_IO_H

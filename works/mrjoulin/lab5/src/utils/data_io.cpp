/**
 * @file data_io.cpp
 * @brief CIFAR-100 binary files, predictions, index lists and checkpoints.
 *
 * Checkpoint format (little-endian, 18.8 MB):
 *   8 bytes   magic "LAB5CNN1"
 *   uint32    parameter count (4703908 for the base network)
 *   6 floats  per-channel mean and std of the pixels, R, G, B, 0..255 units
 *   floats    parameters in ParamTensors() order
 */

#include "utils/data_io.h"

// Standard library and the remaining project headers.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

#include "kernels/cnn.h"
#include "utils/errors.h"

namespace lab5 {
namespace {

constexpr char checkpoint_magic[] = "LAB5CNN1";
constexpr std::size_t magic_bytes = sizeof(checkpoint_magic) - 1;
constexpr std::size_t header_bytes =
    magic_bytes + sizeof(std::uint32_t) + 2 * image_channels * sizeof(float);

std::size_t CheckpointBytes() {
  return header_bytes + ParamCount() * sizeof(float);
}

std::vector<char> ReadAll(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw InputError("cannot open '" + path + "'");
  }
  const std::streamsize size = file.tellg();
  std::vector<char> bytes(size > 0 ? static_cast<std::size_t>(size) : 0);
  file.seekg(0);
  if (size < 0 || !file.read(bytes.data(), size)) {
    throw InputError("cannot read '" + path + "'");
  }
  return bytes;
}

// Writes `bytes` to path + ".tmp" and renames it over path.
void WriteReplacing(const std::string& path, const void* data,
                    std::size_t size) {
  const std::string tmp = path + ".tmp";
  std::FILE* file = std::fopen(tmp.c_str(), "wb");
  if (file == nullptr) {
    throw RuntimeFailure("cannot write '" + path + "'");
  }
  bool ok = std::fwrite(data, 1, size, file) == size;
  ok = std::fclose(file) == 0 && ok;
  std::error_code error;
  if (ok) {
    std::filesystem::rename(tmp, path, error);
  }
  if (!ok || error) {
    std::filesystem::remove(tmp, error);
    throw RuntimeFailure("error while writing '" + path + "'");
  }
}

template <typename T>
void Append(std::vector<char>& out, const T* values, std::size_t count) {
  const char* bytes = reinterpret_cast<const char*>(values);
  out.insert(out.end(), bytes, bytes + count * sizeof(T));
}

}  // namespace

Dataset ReadCifar(const std::string& path) {
  const std::vector<char> bytes = ReadAll(path);
  if (bytes.empty() || bytes.size() % record_bytes != 0) {
    throw InputError("'" + path + "' is empty or not a whole number of " +
                     std::to_string(record_bytes) + "-byte records");
  }
  Dataset data;
  data.count = static_cast<int>(bytes.size() / record_bytes);
  data.images.resize(static_cast<std::size_t>(data.count) * image_bytes);
  data.labels.resize(data.count);
  for (int i = 0; i < data.count; ++i) {
    const auto* record = reinterpret_cast<const unsigned char*>(bytes.data()) +
                         static_cast<std::size_t>(i) * record_bytes;
    if (record[0] >= coarse_classes || record[1] >= class_count) {
      throw InputError("'" + path + "': record " + std::to_string(i) +
                       " has a label out of range");
    }
    data.labels[i] = record[1];
    std::memcpy(&data.images[static_cast<std::size_t>(i) * image_bytes],
                record + 2, image_bytes);
  }
  return data;
}

void CheckOutputPath(const std::string& output,
                     const std::vector<std::string>& others) {
  for (const std::string& other : others) {
    std::error_code error;
    if (std::filesystem::equivalent(output, other, error) && !error) {
      throw RuntimeFailure("--output '" + output + "' is the same file as '" +
                           other + "'");
    }
  }
}

void WriteInts(const std::string& path, const std::vector<int>& values) {
  std::string text;
  for (const int value : values) {
    text += std::to_string(value);
    text += '\n';
  }
  WriteReplacing(path, text.data(), text.size());
}

void SaveCheckpoint(const std::string& path, const Checkpoint& checkpoint) {
  std::vector<char> out;
  out.reserve(CheckpointBytes());
  out.insert(out.end(), checkpoint_magic, checkpoint_magic + magic_bytes);
  const auto count = static_cast<std::uint32_t>(checkpoint.params.size());
  Append(out, &count, 1);
  Append(out, checkpoint.norm.mean, image_channels);
  Append(out, checkpoint.norm.std, image_channels);
  Append(out, checkpoint.params.data(), checkpoint.params.size());
  WriteReplacing(path, out.data(), out.size());
}

Checkpoint LoadCheckpoint(const std::string& path) {
  const std::vector<char> bytes = ReadAll(path);
  std::uint32_t count = 0;
  if (bytes.size() == CheckpointBytes()) {
    std::memcpy(&count, bytes.data() + magic_bytes, sizeof(count));
  }
  if (bytes.size() != CheckpointBytes() ||
      std::memcmp(bytes.data(), checkpoint_magic, magic_bytes) != 0 ||
      count != ParamCount()) {
    throw InputError("'" + path + "' is not a checkpoint of this network");
  }
  Checkpoint checkpoint;
  const char* cursor = bytes.data() + magic_bytes + sizeof(count);
  std::memcpy(checkpoint.norm.mean, cursor, sizeof(checkpoint.norm.mean));
  cursor += sizeof(checkpoint.norm.mean);
  std::memcpy(checkpoint.norm.std, cursor, sizeof(checkpoint.norm.std));
  cursor += sizeof(checkpoint.norm.std);
  checkpoint.params.resize(count);
  std::memcpy(checkpoint.params.data(), cursor, count * sizeof(float));
  bool ok = true;
  for (int c = 0; c < image_channels; ++c) {
    ok = ok && std::isfinite(checkpoint.norm.mean[c]) &&
         checkpoint.norm.std[c] > 0.0f && std::isfinite(checkpoint.norm.std[c]);
  }
  for (const float value : checkpoint.params) {
    ok = ok && std::isfinite(value);
  }
  if (!ok) {
    throw InputError("checkpoint '" + path + "' holds non-finite values");
  }
  return checkpoint;
}

}  // namespace lab5

#include "io/checkpoint.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace lab5 {
namespace {

constexpr std::array<char, 8> magic_constant{'L', 'A', 'B', '5',
                                             'C', 'K', 'P', '1'};
constexpr std::array<char, 8> normalized_magic_constant{'L', 'A', 'B', '5',
                                                        'C', 'K', 'P', '2'};
constexpr std::streamoff header_size_constant =
    magic_constant.size() + sizeof(std::uint32_t);
constexpr std::streamoff max_checkpoint_bytes_constant = 128 * 1024 * 1024;
constexpr std::streamoff parameter_bytes_constant = sizeof(float);
constexpr std::size_t max_parameters_constant =
    (max_checkpoint_bytes_constant - header_size_constant) /
    parameter_bytes_constant;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

bool AllFinite(const std::vector<float> &parameters) {
  return std::all_of(parameters.begin(), parameters.end(),
                     [](float value) { return std::isfinite(value); });
}

void CheckCheckpointOutput(const std::filesystem::path &path) {
  const auto status = std::filesystem::symlink_status(path);
  if (status.type() == std::filesystem::file_type::not_found) {
    return;
  }
  if (!std::filesystem::is_regular_file(status) ||
      std::filesystem::hard_link_count(path) != 1) {
    throw std::runtime_error(
        "Checkpoint output must be a regular file with one link: " +
        path.string());
  }
}

}  // namespace

std::vector<float> ReadCheckpoint(const std::filesystem::path &path,
                                  bool *normalized) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error)) {
    throw std::invalid_argument("Expected a checkpoint file: " + path.string());
  }
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const std::streamoff size = input.tellg();
  if (size <= header_size_constant || size > max_checkpoint_bytes_constant) {
    throw std::invalid_argument("Invalid checkpoint size: " + path.string());
  }
  input.seekg(0);

  std::array<char, magic_constant.size()> magic{};
  std::uint32_t count = 0;
  input.read(magic.data(), magic.size());
  input.read(reinterpret_cast<char *>(&count), sizeof(count));
  if (!input ||
      (magic != magic_constant && magic != normalized_magic_constant) ||
      count == 0 || count > max_parameters_constant ||
      size != header_size_constant + count * parameter_bytes_constant) {
    throw std::invalid_argument("Invalid checkpoint header: " + path.string());
  }

  std::vector<float> parameters(count);
  if (!input.read(reinterpret_cast<char *>(parameters.data()),
                  size - header_size_constant) ||
      !AllFinite(parameters)) {
    throw std::invalid_argument("Invalid checkpoint parameters: " +
                                path.string());
  }
  if (normalized) {
    *normalized = magic == normalized_magic_constant;
  }
  return parameters;
}

void WriteCheckpoint(const std::filesystem::path &path,
                     const std::vector<float> &parameters, bool normalized) {
  if (parameters.empty() || parameters.size() > max_parameters_constant ||
      !AllFinite(parameters)) {
    throw std::runtime_error("Invalid parameters for checkpoint");
  }
  CheckCheckpointOutput(path);
  std::ofstream output(path, std::ios::binary);
  const auto count = static_cast<std::uint32_t>(parameters.size());
  const auto &magic = normalized ? normalized_magic_constant : magic_constant;
  output.write(magic.data(), magic.size());
  output.write(reinterpret_cast<const char *>(&count), sizeof(count));
  output.write(reinterpret_cast<const char *>(parameters.data()),
               parameters.size() * sizeof(float));
  output.close();
  if (!output) {
    throw std::runtime_error("Cannot write checkpoint: " + path.string());
  }
}

}  // namespace lab5

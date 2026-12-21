#pragma once

#include <filesystem>
#include <vector>

namespace lab5 {

// The model is responsible for the order and shapes of its flattened
// parameters.
std::vector<float> ReadCheckpoint(const std::filesystem::path &path,
                                  bool *normalized = nullptr);
void WriteCheckpoint(const std::filesystem::path &path,
                     const std::vector<float> &parameters,
                     bool normalized = false);

}  // namespace lab5

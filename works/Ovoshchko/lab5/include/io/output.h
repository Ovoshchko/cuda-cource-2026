#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>

namespace lab5 {

void RejectOutputAlias(const std::filesystem::path &output,
                       const std::filesystem::path &source);
void WritePredictions(const std::filesystem::path &path,
                      const std::vector<int> &predictions);
void WriteErrorIndices(const std::filesystem::path &path,
                       const std::vector<std::size_t> &indices);

}  // namespace lab5

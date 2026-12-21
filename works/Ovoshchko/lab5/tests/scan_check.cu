#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "kernels/kernels.h"
#include "test_tools.h"

namespace {

using namespace lab5;
using namespace lab5::test;

std::vector<std::size_t> ReferenceIndices(const std::vector<int> &mask) {
  std::vector<std::size_t> indices(mask.size());
  std::iota(indices.begin(), indices.end(), std::size_t{0});
  const auto end = std::remove_if(indices.begin(), indices.end(),
                                  [&mask](auto i) { return mask[i] == 0; });
  indices.erase(end, indices.end());
  return indices;
}

void CheckMask(std::string_view name, const std::vector<int> &mask,
               CudaStream stream) {
  std::vector<std::size_t> expected_offsets(mask.size());
  std::exclusive_scan(mask.begin(), mask.end(), expected_offsets.begin(),
                      std::size_t{0});
  const auto expected_indices = ReferenceIndices(mask);

  const auto gpu_mask = Upload(mask, stream);
  const auto offsets = AllocateDevice<std::size_t>(mask.size());
  const auto indices = AllocateDevice<std::size_t>(expected_indices.size());
  ExclusiveScan(gpu_mask.get(), mask.size(), offsets.get(), stream);
  ScatterErrors(gpu_mask.get(), offsets.get(), mask.size(), indices.get(),
                stream);
  if (Download(offsets.get(), mask.size(), stream) != expected_offsets ||
      Download(indices.get(), expected_indices.size(), stream) !=
          expected_indices ||
      CompactErrors(gpu_mask.get(), mask.size(), stream) != expected_indices) {
    throw std::runtime_error(std::string(name) + " differs from the reference");
  }
  std::cout << name << " n=" << mask.size()
            << " errors=" << expected_indices.size() << " passed\n";
}

std::vector<int> RandomMask(std::size_t size) {
  std::mt19937 random(42);
  std::vector<int> mask(size);
  for (auto &bit : mask) {
    bit = random() % 3 == 0;
  }
  return mask;
}

void BenchmarkScan(const std::vector<int> &mask, CudaStream stream) {
  constexpr int repeats_constant = 20;
  const auto gpu_mask = Upload(mask, stream);
  const auto offsets = AllocateDevice<std::size_t>(mask.size());
  const auto indices = AllocateDevice<std::size_t>(mask.size());
  const auto scan_ms = Measure(stream, repeats_constant, [&] {
    ExclusiveScan(gpu_mask.get(), mask.size(), offsets.get(), stream);
  });
  const auto scatter_ms = Measure(stream, repeats_constant, [&] {
    ScatterErrors(gpu_mask.get(), offsets.get(), mask.size(), indices.get(),
                  stream);
  });
  const auto compact_ms = Measure(stream, repeats_constant, [&] {
    CompactErrors(gpu_mask.get(), mask.size(), stream);
  });
  std::cout << "benchmark n=" << mask.size() << " repeats=" << repeats_constant
            << " scan_ms=" << scan_ms << " scatter_ms=" << scatter_ms
            << " compact_ms=" << compact_ms << '\n';
}

}  // namespace

int main() {
  try {
    auto stream = lab5::MakeCudaStream();
    CheckMask("empty", {}, stream.get());
    CheckMask("single-error", {1}, stream.get());
    CheckMask("no-errors", std::vector<int>(513, 0), stream.get());
    CheckMask("all-errors", std::vector<int>(1025, 1), stream.get());
    CheckMask("partial-block", RandomMask(1031), stream.get());
    auto multilevel = RandomMask(512 * 512 + 17);
    CheckMask("multi-level", multilevel, stream.get());
    BenchmarkScan(multilevel, stream.get());
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
